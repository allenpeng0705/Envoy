"""Command line: train, sample, profile, and fetch the character corpus.

Run from the repository root:

    python -m envoy train --config configs/a_gpt_cpu.yaml
    python -m envoy infer --checkpoint runs/a_gpt_cpu/ckpt.pt --prompt "ROMEO:"
    python -m envoy profile --config configs/a_gpt.yaml

中文: 命令行：训练、采样、看性能、下载字符语料。

在仓库根目录运行，例如上面的三条命令。
"""

from __future__ import annotations

import argparse
import json
import logging
import urllib.request
from pathlib import Path

import torch

from envoy import __version__
from envoy.checkpoint import load_model
from envoy.config import load_run_config
from envoy.eval.profile import flop_report, format_report, report_from_config, time_train_step
from envoy.model.scales import SCALES, get_scale
from envoy.infer.engine import generate
from envoy.model.gpt import GPT
from envoy.runtime import pick_device, set_seed
from envoy.train.data import load_text
from envoy.train.loop import train
from envoy.train.tokenizer import DEEPSEEK_TOKENIZER_PATH, load_tokenizer

# Karpathy's character-level Shakespeare file, the one nanoGPT's shakespeare_char uses.
# The copy in data/ is already in this repo. This URL is the refresh path.
# Karpathy 的字符级莎士比亚，也就是 nanoGPT shakespeare_char 用的那份。
# data/ 里已经有一份。这个 URL 用来重新下载。
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
# DeepSeek-V3's published byte-level BPE. V4 uses the same merges for ordinary text.
# The mirror is the fallback when huggingface.co does not connect.
# DeepSeek-V3 公布的字节级 BPE。普通文本上 V4 用同一套合并。
# huggingface.co 连不上时用镜像。
DEEPSEEK_TOKENIZER_URLS = (
    "https://huggingface.co/deepseek-ai/DeepSeek-V3/resolve/main/tokenizer.json",
    "https://hf-mirror.com/deepseek-ai/DeepSeek-V3/resolve/main/tokenizer.json",
)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(prog="envoy", description=f"Envoy {__version__}: dense GPT and Switch MoE.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    scale_help = "teaching keeps the YAML. " + ", ".join(name for name in SCALES if name != "teaching") + " copy that paper's depth and width"
    train_p = sub.add_parser("train", help="train the dense GPT")
    train_p.add_argument("--config", required=True)
    train_p.add_argument("--scale", default=None, choices=tuple(SCALES), help=scale_help)
    train_p.add_argument("--steps", type=int, default=None, help="override train.max_steps")
    train_p.add_argument("--resume", action="store_true")
    train_p.add_argument("--device", default=None)

    infer_p = sub.add_parser("infer", help="sample from a checkpoint")
    infer_p.add_argument("--checkpoint", required=True)
    infer_p.add_argument("--prompt", required=True)
    infer_p.add_argument("--max-new-tokens", type=int, default=None)
    infer_p.add_argument("--temperature", type=float, default=None)
    infer_p.add_argument("--top-k", type=int, default=None)
    infer_p.add_argument("--seed", type=int, default=None)
    infer_p.add_argument("--device", default="auto")
    infer_p.add_argument("--greedy", action="store_true")
    infer_p.add_argument("--no-cache", action="store_true", help="recompute the window every token, as nanoGPT does")

    profile_p = sub.add_parser("profile", help="count parameters and estimate FLOPs")
    profile_p.add_argument("--config", required=True)
    profile_p.add_argument("--scale", default=None, choices=tuple(SCALES), help=scale_help)
    profile_p.add_argument("--time", action="store_true", help="time one forward+backward")
    profile_p.add_argument("--device", default=None)
    profile_p.add_argument("--batch-size", type=int, default=None)

    data_p = sub.add_parser("data", help="download tinyshakespeare.txt or the DeepSeek tokenizer")
    data_p.add_argument("--dest", default="data/tinyshakespeare.txt")
    data_p.add_argument("--tokenizer", choices=("char", "deepseek"), default=None)
    data_p.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "train":
        _train(args)
    elif args.cmd == "infer":
        _infer(args)
    elif args.cmd == "profile":
        _profile(args)
    elif args.cmd == "data":
        _data(args)
    else:
        parser.error(f"unknown command {args.cmd}")


def _train(args) -> None:
    cfg = load_run_config(args.config, scale=args.scale)
    if get_scale(cfg.scale).kind == "production":
        raise SystemExit(_production_refusal(cfg))
    if args.steps is not None:
        cfg.train.max_steps = args.steps
    if args.device is not None:
        cfg.device = args.device
    cfg.resume = args.resume
    path = train(cfg)
    logging.info("checkpoint %s", path)


def _infer(args) -> None:
    device = pick_device(args.device)
    model, tokenizer, payload = load_model(args.checkpoint, device)
    model.eval()
    run_cfg = payload.get("run_config") or {}
    temperature = args.temperature if args.temperature is not None else float(run_cfg.get("temperature", 0.8))
    top_k = args.top_k if args.top_k is not None else int(run_cfg.get("top_k", 40))
    max_new = args.max_new_tokens if args.max_new_tokens is not None else int(run_cfg.get("max_new_tokens", 200))
    if args.seed is not None:
        set_seed(args.seed)
    ids = tokenizer.encode(args.prompt)
    if tokenizer.last_skipped:
        logging.warning("skipped %s prompt characters that are outside the training alphabet", tokenizer.last_skipped)
    if not ids:
        raise SystemExit("prompt is empty after encoding")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate(
        model,
        idx,
        max_new_tokens=max_new,
        temperature=temperature,
        top_k=top_k,
        greedy=args.greedy,
        use_cache=not args.no_cache,
    )
    print(tokenizer.decode(out[0].tolist()))


def _production_refusal(cfg) -> str:
    text = load_text(cfg.data_path)
    cfg.model.vocab_size = load_tokenizer(cfg.tokenizer, text, cfg.tokenizer_path).vocab_size
    report = report_from_config(cfg.model, cfg.scale)
    return (
        f"scale {cfg.scale} sets this block to "
        f"L={cfg.model.n_layer} H={cfg.model.n_head} C={cfg.model.n_embd}.\n"
        f"Stored parameters of this block: {report['parameters']:,}.\n"
        f"{report['paper_citation']} reports {report['paper_total']:,} total "
        f"and {report['paper_active']:,} activated.\n"
        "Those papers use compressed attention and fine-grained experts. "
        "This flag copies their depth and hidden size, and the teaching configs remain the ones that train.\n"
        f"Count it with: python -m envoy profile --config <yaml> --scale {cfg.scale}"
    )


def _profile(args) -> None:
    cfg = load_run_config(args.config, scale=args.scale)
    if args.device is not None:
        cfg.device = args.device
    text = load_text(cfg.data_path)
    tokenizer = load_tokenizer(cfg.tokenizer, text, cfg.tokenizer_path)
    cfg.model.vocab_size = tokenizer.vocab_size
    timing = None
    if get_scale(cfg.scale).kind == "production":
        if args.time:
            raise SystemExit("production scales are counted, not allocated, so --time does not apply")
        report = report_from_config(cfg.model, cfg.scale)
    else:
        device = pick_device(cfg.device)
        model = GPT(cfg.model).to(device)
        report = flop_report(model, cfg.model.block_size)
        if args.time:
            batch = args.batch_size or cfg.train.batch_size
            timing = time_train_step(model, batch, cfg.model.block_size, device)
            report["timing"] = timing
    print(format_report(report, timing))
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _data(args) -> None:
    if args.tokenizer == "deepseek":
        _download(DEEPSEEK_TOKENIZER_URLS, Path(DEEPSEEK_TOKENIZER_PATH), args.force)
        return
    _download((SHAKESPEARE_URL,), Path(args.dest), args.force)


def _download(urls: tuple[str, ...], dest: Path, force: bool) -> None:
    if dest.exists() and not force:
        print(f"already present: {dest} ({dest.stat().st_size} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        print(f"downloading {url}")
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            continue
        print(f"wrote {dest} ({dest.stat().st_size} bytes)")
        return
    raise SystemExit("could not download " + dest.name + "\n" + "\n".join(errors))
