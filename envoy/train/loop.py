"""One trainer for every stage. Stage A only fills in cross-entropy.

The loop is deliberately boring. Architecture changes belong in the model.
This file's job is: batch, forward, loss, backward, step, evaluate, checkpoint.

中文: 所有阶段共用这一个训练器。阶段 A 只填进交叉熵。

循环故意写得很平。结构上的变化放在模型里。
这个文件只做：取 batch、前向、损失、反传、更新、验证、存检查点。
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from envoy.checkpoint import load_training_state, restore_rng, save_checkpoint
from envoy.config import RunConfig, run_config_to_dict
from envoy.eval.profile import flop_report, format_report
from envoy.model.gpt import GPT
from envoy.runtime import pick_device, set_seed
from envoy.train.data import get_batch, load_text, require_split, split_tokens
from envoy.train.losses import total_loss
from envoy.train.tokenizer import load_tokenizer

log = logging.getLogger("envoy.train")


def train(cfg: RunConfig) -> Path:
    """Train until ``max_steps``. Returns the last checkpoint path.

    中文: 训练到 ``max_steps``。返回最后一份检查点的路径。
    """
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    if cfg.dtype != "float32" and device.type != "cuda":
        log.warning(
            "dtype %s is applied as autocast on CUDA only; using float32 on %s",
            cfg.dtype,
            device.type,
        )

    # Step 1. Text -> closed character vocabulary -> token ids -> train/val cut.
    # The cut is contiguous, as in nanoGPT's shakespeare_char.
    # 第 1 步. 文本 -> 封闭的字符词表 -> token 编号 -> 训练/验证切开。
    # 切开是连续的，和 nanoGPT 的 shakespeare_char 一样。
    text = load_text(cfg.data_path)
    tokenizer = load_tokenizer(cfg.tokenizer, text, cfg.tokenizer_path)
    train_ids, val_ids = split_tokens(tokenizer.encode(text), cfg.train_frac)
    require_split("train", train_ids, cfg.model.block_size)
    require_split("val", val_ids, cfg.model.block_size)

    # Step 2. The model cannot be built until the vocabulary size is known,
    # because the embedding and the LM head both have that many rows.
    # 第 2 步. 词表大小确定之前不能建模型，因为 embedding 和语言模型头都有这么多行。
    cfg.model.vocab_size = tokenizer.vocab_size
    cfg.model.validate()
    model = GPT(cfg.model).to(device)
    optimizer = build_adamw(
        model,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=cfg.train.betas,
        device=device,
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    profile = flop_report(model, cfg.model.block_size)
    (out_dir / "profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    log.info("\n%s", format_report(profile))
    log.info(
        "tokens: train %s, val %s, vocab %s",
        f"{len(train_ids):,}",
        f"{len(val_ids):,}",
        tokenizer.vocab_size,
    )

    completed = 0
    best_val = float("inf")
    if cfg.resume:
        payload = load_training_state(out_dir / "ckpt.pt", device)
        model.load_state_dict(payload["model"])
        if payload.get("optimizer") is not None:
            optimizer.load_state_dict(payload["optimizer"])
        restore_rng(payload)
        completed = int(payload["completed_steps"])
        best_val = float(payload["best_val"])
        log.info("resumed at step %s, best val %.4f", completed, best_val)
    elif metrics_path.exists():
        metrics_path.unlink()

    amp = _amp(device, cfg.dtype)
    running_loss = 0.0
    running_steps = 0
    tok_s_sum = 0.0
    train_cfg = cfg.train

    # Step 0 in the metrics file is the untrained model, so a later plot
    # has a baseline that is not already one gradient step old.
    # 指标文件里的第 0 步是还没训练的模型，后面的曲线才有一个没被梯度动过的基线。
    if completed == 0:
        _evaluate_and_save(
            model, optimizer, tokenizer, cfg, device, train_ids, val_ids,
            completed, best_val, metrics_path, running_loss=None, tokens_per_sec=None,
        )
        best_val = _read_best(out_dir)

    while completed < train_cfg.max_steps:
        # Step 3. Learning rate for this step. Linear warmup, then cosine down to min_lr.
        # The step index is the number of updates already finished.
        # 第 3 步. 这一步的学习率。先线性升温，再余弦降到 min_lr。
        # 步数指的是已经完成的更新次数。
        lr = learning_rate(completed, train_cfg.warmup_steps, train_cfg.max_steps, train_cfg.lr, train_cfg.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Step 4. Accumulate gradients over several micro-batches, then one update.
        # Dividing the loss by grad_accum keeps the update the same size as if
        # the micro-batches had been one big batch. Forgetting the division
        # silently multiplies the learning rate.
        # The clock wraps only this update, so a later eval cannot divide one
        # batch of tokens by a multi-step window and report a nonsense rate.
        # 第 4 步. 几个小 batch 的梯度累加起来，再更新一次。
        # 损失要除以 grad_accum，这样更新幅度才等于把它们合成一个大 batch。
        # 忘了除，等于把学习率悄悄乘了这么多倍。
        # 计时只包住这一次更新，避免后面的验证用“一个 batch 的 token”去除“很多步的时间”。
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        micro_loss = 0.0
        expert_counts = None
        last_balance = None
        for _micro in range(train_cfg.grad_accum):
            x, y = get_batch(train_ids, cfg.model.block_size, train_cfg.batch_size, device)
            with amp:
                # The model returns logits plus, for MoE, a balance term.
                # total_loss adds that term. A dense forward leaves aux empty,
                # so this line is the same call as stage A.
                # 模型返回 logits；MoE 还会带一个均衡项。
                # total_loss 把那一项加上。稠密前向的 aux 是空的，
                # 所以这一行和阶段 A 是同一次调用。
                result = model(x)
                loss, parts = total_loss(result.logits, y, aux=result.aux)
            (loss / train_cfg.grad_accum).backward()
            micro_loss += loss.item()
            if "balance" in parts:
                last_balance = float(parts["balance"])
            if result.expert_counts is not None:
                counts = result.expert_counts.detach()
                expert_counts = counts if expert_counts is None else expert_counts + counts
        micro_loss /= train_cfg.grad_accum

        # Step 5. Clip the global L2 norm of the gradients. A bad batch can
        # otherwise take one huge step and blow up the residual stream.
        # 第 5 步. 把梯度的全局 L2 范数裁到上限。否则一个坏 batch 会走出巨大的一步，把残差流打爆。
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()
        completed += 1
        step_seconds = max(time.perf_counter() - step_started, 1e-9)
        token_count = train_cfg.batch_size * cfg.model.block_size * train_cfg.grad_accum
        step_tok_s = token_count / step_seconds
        running_loss += micro_loss
        running_steps += 1
        tok_s_sum += step_tok_s

        if completed % train_cfg.log_interval == 0:
            balance_note = "" if last_balance is None else f"  balance {last_balance:.3f}"
            expert_note = ""
            if expert_counts is not None:
                expert_note = "  experts " + _format_expert_fraction(expert_counts)
            log.info(
                "step %s  train %.4f  lr %.2e  tok/s %.0f%s%s",
                completed,
                running_loss / running_steps,
                lr,
                tok_s_sum / running_steps,
                balance_note,
                expert_note,
            )
            running_loss = 0.0
            running_steps = 0
            tok_s_sum = 0.0

        if completed % train_cfg.eval_interval == 0 or completed == train_cfg.max_steps:
            # Prefer the rate of the steps since the last log. If this eval
            # lands on a log step, those counters were just cleared, so use
            # the step we just measured.
            # 用上次打印以来的速度。如果验证正好落在打印步上，计数已经被清掉，
            # 就用刚刚这一步的速度。
            if running_steps:
                eval_tok_s = tok_s_sum / running_steps
            else:
                eval_tok_s = step_tok_s
            best_val = _evaluate_and_save(
                model, optimizer, tokenizer, cfg, device, train_ids, val_ids,
                completed, best_val, metrics_path, running_loss=micro_loss, tokens_per_sec=eval_tok_s,
                expert_counts=expert_counts,
            )

    return out_dir / "ckpt.pt"


def learning_rate(step: int, warmup: int, max_steps: int, lr: float, min_lr: float) -> float:
    """Linear warmup, then cosine decay from ``lr`` to ``min_lr``. Same schedule as nanoGPT.

    中文: 先线性升温，再从 ``lr`` 余弦降到 ``min_lr``。和 nanoGPT 同一个日程。
    """
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / max(1, max_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (lr - min_lr)


def build_adamw(model, lr: float, weight_decay: float, betas: tuple[float, float], device: torch.device):
    """AdamW, with decay on matrices only. Biases and norm scales are 1D and are not decayed.

    nanoGPT uses this rule: a parameter with ndim >= 2 is a matmul or an
    embedding and gets decay; a vector does not. Fused AdamW is CUDA-only.

    中文: AdamW，只对矩阵做权重衰减。bias 和 norm 的缩放是一维的，不衰减。

    nanoGPT 的规则：维度 >= 2 的参数是矩阵乘或 embedding，要衰减；向量不衰减。
    融合版 AdamW 只在 CUDA 上用。
    """
    decay, nodecay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else nodecay).append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    fused = device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
    extra = {"fused": True} if fused else {}
    n_decay = sum(p.numel() for p in decay)
    n_nodecay = sum(p.numel() for p in nodecay)
    log.info(
        "AdamW decay tensors %s (%s params), no-decay tensors %s (%s params), fused %s",
        len(decay),
        f"{n_decay:,}",
        len(nodecay),
        f"{n_nodecay:,}",
        fused,
    )
    return torch.optim.AdamW(groups, lr=lr, betas=betas, **extra)


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids, cfg: RunConfig, device) -> dict[str, float]:
    """Mean token cross-entropy on a handful of random windows. The model is returned to train mode.

    中文: 在若干个随机窗口上求 token 交叉熵的平均。结束时模型回到训练模式。
    """
    model.eval()
    losses = {}
    for name, data in ("train", train_ids), ("val", val_ids):
        total = 0.0
        for _ in range(cfg.train.eval_batches):
            x, y = get_batch(data, cfg.model.block_size, cfg.train.batch_size, device)
            result = model(x)
            loss, _parts = total_loss(result.logits, y, aux=result.aux)
            total += loss.item()
        losses[name] = total / cfg.train.eval_batches
    model.train()
    return losses


def _evaluate_and_save(
    model, optimizer, tokenizer, cfg, device, train_ids, val_ids,
    completed, best_val, metrics_path, running_loss, tokens_per_sec,
    expert_counts=None,
) -> float:
    losses = estimate_loss(model, train_ids, val_ids, cfg, device)
    improved = losses["val"] < best_val
    if improved:
        best_val = losses["val"]
    record = {
        "step": completed,
        "train_loss": losses["train"],
        "val_loss": losses["val"],
        "lr": learning_rate(completed, cfg.train.warmup_steps, cfg.train.max_steps, cfg.train.lr, cfg.train.min_lr),
        "tokens_per_sec": tokens_per_sec,
        "last_train_batch": running_loss,
    }
    if expert_counts is not None:
        total = expert_counts.sum(dim=0)
        record["expert_fraction"] = (total / total.sum().clamp_min(1)).tolist()
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    log.info(
        "eval step %s  train %.4f  val %.4f%s",
        completed,
        losses["train"],
        losses["val"],
        "  (best)" if improved else "",
    )
    payload_cfg = run_config_to_dict(cfg)
    out = Path(cfg.out_dir)
    save_checkpoint(out / "ckpt.pt", model, optimizer, completed, best_val, tokenizer, payload_cfg)
    if improved:
        save_checkpoint(out / "ckpt_best.pt", model, optimizer, completed, best_val, tokenizer, payload_cfg)
    return best_val


def _format_expert_fraction(expert_counts: torch.Tensor) -> str:
    """One line of fractions, summed over layers. Each number is one expert.

    中文: 一行比例，把各层加在一起。每个数是一个专家。
    """
    total = expert_counts.sum(dim=0)
    fraction = total / total.sum().clamp_min(1)
    return "[" + " ".join(f"{value:.2f}" for value in fraction.tolist()) + "]"


def _read_best(out_dir: Path) -> float:
    payload = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    return float(payload["best_val"])


def _amp(device: torch.device, dtype_name: str):
    if dtype_name == "float32" or device.type != "cuda":
        return nullcontext()
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_name]
    return torch.autocast(device_type="cuda", dtype=dtype)
