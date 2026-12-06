"""Parameter count and the FLOP estimate shared by every later stage.

The training formula is the one nanoGPT uses in ``estimate_mfu``, which cites
the PaLM paper's appendix:

    FLOPs per token (forward + backward) ≈ 6N + 12 * L * H * Q * T

``N`` is ``model.flops_n()``. ``L`` layers, ``H`` heads, ``Q`` head dim,
``T`` block size. The ``6N`` counts parameter matmuls (about ``2N`` forward
and ``4N`` backward). The second term is the attention score matmul, which
has no parameters: forward is ``4 * L * H * Q * T`` per token (QK^T and AV),
and the ``12`` is that forward cost times three, the same 1:2 forward-to-
backward ratio used for the parameters.

Inference drops the backward, so:

    FLOPs per token (forward) ≈ 2N + 4 * L * H * Q * T

These are estimates, not profiler traces. They exist so stage B can show
"stored parameters up, FLOPs per token almost flat".

中文: 参数量，以及后面每个阶段共用的 FLOP 估计。

训练公式就是 nanoGPT 在 ``estimate_mfu`` 里用的那条，它引用了 PaLM 论文的附录:

    每个 token 的 FLOPs（前向 + 反向）≈ 6N + 12 * L * H * Q * T

``N`` 是 ``model.flops_n()``。``L`` 层，``H`` 头，``Q`` 头宽，``T`` 上下文长度。
``6N`` 算的是带参数的矩阵乘（前向大约 ``2N``，反向大约 ``4N``）。
第二项是没有参数的注意力分数乘法：每个 token 的前向是 ``4 * L * H * Q * T``
（QK^T 和 AV），``12`` 是把这个前向代价乘三，参数项也是这个 1:2 的前向/反向比。

推理没有反向，所以:

    每个 token 的 FLOPs（前向）≈ 2N + 4 * L * H * Q * T

这是估计，不是 profiler 的实测。它存在，是为了让阶段 B 能写出
“存下来的参数变多，每个 token 的 FLOPs 几乎不变”。
"""

from __future__ import annotations

import time

import torch

from envoy.model.config import ModelConfig
from envoy.model.count import parameter_counts
from envoy.model.gpt import GPT
from envoy.model.scales import get_scale
from envoy.train.losses import token_cross_entropy


def report_from_config(config: ModelConfig, scale_name: str) -> dict:
    """Same table as ``flop_report``, counted from the config.

    Production scales never construct the module. The teaching path still
    builds one and uses ``flop_report``, which reads the live parameters.

    中文: 和 ``flop_report`` 同一张表，数字从配置加出来。

    生产规模不会去构造模块。教学路径仍会建一个模块，并用 ``flop_report``
    去读真实参数。
    """
    counts = parameter_counts(config)
    spec = get_scale(scale_name)
    head_dim = config.head_dim
    attn_fwd = 4 * config.n_layer * config.n_head * head_dim * config.block_size
    n = counts["flops_n"]
    architecture = config.mlp
    report = {
        "stage": "B" if architecture == "moe" else "A",
        "architecture": architecture,
        "n_experts": config.n_experts if architecture == "moe" else 0,
        "moe_top_k": config.moe_top_k if architecture == "moe" else 0,
        "parameters": counts["parameters"],
        "active_parameters": counts["active_parameters"],
        "flops_n": n,
        "position_parameters": counts["position_parameters"],
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_embd": config.n_embd,
        "head_dim": head_dim,
        "block_size": config.block_size,
        "vocab_size": config.vocab_size,
        "norm": config.norm,
        "pos_encoding": config.pos_encoding,
        "ffn": config.ffn,
        "ffn_hidden": config.ffn_hidden(),
        "router": config.router,
        "n_shared_experts": config.n_shared_experts,
        "n_dense_layers": config.n_dense_layers,
        "train_flops_per_token": 6 * n + 3 * attn_fwd,
        "infer_flops_per_token": 2 * n + attn_fwd,
        "scale": scale_name,
    }
    if spec.kind == "production":
        report["paper_citation"] = spec.citation
        report["paper_total"] = spec.paper_total
        report["paper_active"] = spec.paper_active
        report["paper_heads"] = spec.paper_heads
        report["paper_routed_experts"] = spec.paper_routed_experts
        report["paper_active_experts"] = spec.paper_active_experts
        report["paper_shared_experts"] = spec.paper_shared_experts
        report["paper_expert_intermediate"] = spec.paper_expert_intermediate
        report["paper_context"] = spec.paper_context
    return report


def flop_report(model: GPT, block_size: int) -> dict:
    cfg = model.config
    head_dim = cfg.head_dim
    attn_fwd = 4 * cfg.n_layer * cfg.n_head * head_dim * block_size
    n = model.flops_n()
    architecture = cfg.mlp
    return {
        "stage": "B" if architecture == "moe" else "A",
        "architecture": architecture,
        "n_experts": cfg.n_experts if architecture == "moe" else 0,
        "moe_top_k": cfg.moe_top_k if architecture == "moe" else 0,
        "parameters": model.num_params(),
        "active_parameters": model.active_params(),
        "flops_n": n,
        "position_parameters": 0 if model.pos_emb is None else model.pos_emb.weight.numel(),
        "n_layer": cfg.n_layer,
        "n_head": cfg.n_head,
        "n_embd": cfg.n_embd,
        "head_dim": head_dim,
        "block_size": block_size,
        "vocab_size": cfg.vocab_size,
        "norm": cfg.norm,
        "pos_encoding": cfg.pos_encoding,
        "ffn": cfg.ffn,
        "ffn_hidden": cfg.ffn_hidden(),
        "router": cfg.router,
        "n_shared_experts": cfg.n_shared_experts,
        "n_dense_layers": cfg.n_dense_layers,
        "train_flops_per_token": 6 * n + 3 * attn_fwd,
        "infer_flops_per_token": 2 * n + attn_fwd,
    }


def time_train_step(
    model: GPT,
    batch_size: int,
    block_size: int,
    device: torch.device,
    repeats: int = 3,
) -> dict:
    """Time a forward plus a backward. The optimizer is not included.

    The ``6N`` formula does not include Adam. Timing Adam would mix a memory-bound
    update into a FLOP estimate that is about matmuls.

    中文: 计一次前向加一次反向的时间。不算优化器。

    ``6N`` 不含 Adam。把 Adam 算进去，会把一次偏内存的更新混进一个针对矩阵乘的估计。
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    model.train()
    vocab = model.config.vocab_size
    x = torch.randint(0, vocab, (batch_size, block_size), device=device)
    y = torch.randint(0, vocab, (batch_size, block_size), device=device)

    def once() -> None:
        logits = model(x).logits
        loss = token_cross_entropy(logits, y)
        loss.backward()
        model.zero_grad(set_to_none=True)

    once()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        once()
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / repeats
    tokens = batch_size * block_size
    return {
        "batch_size": batch_size,
        "repeats": repeats,
        "seconds_per_step": seconds,
        "tokens_per_sec": tokens / seconds,
        "device": device.type,
    }


def format_report(report: dict, timing: dict | None = None) -> str:
    """Text table for the log and for ``envoy profile``.

    中文: 写进日志和 ``envoy profile`` 的文本表。
    """
    lines = [
        f"Envoy stage {report['stage']} profile  /  阶段 {report['stage']} 性能",
        f"parameters:            {report['parameters']:,}",
        f"active parameters:     {report['active_parameters']:,}",
        f"N in 6N:               {report['flops_n']:,}",
        f"position parameters:   {report['position_parameters']:,}",
        f"shape:                 L={report['n_layer']} H={report['n_head']} "
        f"C={report['n_embd']} T={report['block_size']} V={report['vocab_size']}",
        f"block:                 norm={report['norm']} pos={report['pos_encoding']} "
        f"mlp={report['architecture']} ffn={report['ffn']}",
    ]
    if report.get("architecture") == "moe":
        lines.append(
            f"experts:               {report['n_experts']} routed, top-{report['moe_top_k']}, "
            f"{report['n_shared_experts']} shared, router={report['router']}"
        )
        lines.append(
            f"ffn width:             {report['ffn_hidden']}  "
            f"dense layers first: {report['n_dense_layers']}"
        )
    lines.extend(
        [
            f"train FLOPs/token:     {report['train_flops_per_token']:,.0f}",
            f"infer FLOPs/token:     {report['infer_flops_per_token']:,.0f}",
        ]
    )
    if timing is not None:
        lines.append(
            f"timed fwd+bwd:         {timing['tokens_per_sec']:,.0f} tok/s "
            f"on {timing['device']}  (batch {timing['batch_size']}, "
            f"{timing['seconds_per_step']:.3f}s, Adam not included)"
        )
    if "paper_total" in report:
        lines.extend(
            [
                f"scale:                 {report['scale']}",
                f"paper:                 {report['paper_citation']}",
                f"paper total / active:  {report['paper_total']:,} / {report['paper_active']:,}",
                f"paper heads:           {report['paper_heads']}",
                f"paper experts:         {report['paper_routed_experts']} routed, "
                f"top-{report['paper_active_experts']}, "
                f"{report['paper_shared_experts']} shared, "
                f"intermediate {report['paper_expert_intermediate']}",
                f"paper context:         {report['paper_context']:,}",
                "this block:            depth and hidden size only; "
                "head width stays 64; expert count stays the YAML value",
            ]
        )
    return "\n".join(lines)
