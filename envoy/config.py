"""Load a YAML run file into the dataclasses the trainer and the CLI share.

Paths in the YAML are relative to the current working directory. Run commands
from the repository root.

中文: 把一份 YAML 运行配置读成训练器和命令行共用的数据结构。

YAML 里的路径相对于当前工作目录。请在仓库根目录运行命令。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from envoy.model.config import ModelConfig
from envoy.model.scales import apply_scale, get_scale


class ConfigError(ValueError):
    pass


@dataclass
class TrainConfig:
    batch_size: int
    grad_accum: int
    max_steps: int
    eval_interval: int
    eval_batches: int
    log_interval: int
    lr: float
    min_lr: float
    warmup_steps: int
    weight_decay: float
    betas: tuple[float, float]
    grad_clip: float


@dataclass
class RunConfig:
    run_name: str
    seed: int
    device: str
    dtype: str
    model: ModelConfig
    data_path: str
    train_frac: float
    train: TrainConfig
    temperature: float
    top_k: int
    max_new_tokens: int
    out_dir: str
    resume: bool = False
    # "teaching" keeps the YAML shape. A production name copies a paper's depth and width.
    # "teaching" 沿用 YAML 里的形状。生产规模的名字会抄论文的深度和宽度。
    scale: str = "teaching"
    # "char" fits a character vocabulary on the file. "deepseek" loads DeepSeek-V3's BPE.
    # "char" 在文件上拟合字符词表。"deepseek" 加载 DeepSeek-V3 的 BPE。
    tokenizer: str = "char"
    tokenizer_path: str = "data/deepseek-v3/tokenizer.json"


def load_run_config(path: str | Path, scale: str | None = None) -> RunConfig:
    file = Path(path)
    if not file.is_file():
        raise ConfigError(f"config not found: {file}")
    raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")
    model_raw = _section(raw, "model")
    train_raw = _section(raw, "train")
    data_raw = _section(raw, "data")
    infer_raw = _section(raw, "infer")
    betas = train_raw.get("betas", [0.9, 0.95])
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ConfigError("train.betas must be [beta1, beta2]")
    dtype = str(raw.get("dtype", "float32"))
    if dtype not in ("float32", "bfloat16", "float16"):
        raise ConfigError("dtype must be float32, bfloat16, or float16")
    model = ModelConfig(
        vocab_size=int(model_raw.get("vocab_size", 0)),
        block_size=int(model_raw["block_size"]),
        n_layer=int(model_raw["n_layer"]),
        n_head=int(model_raw["n_head"]),
        n_embd=int(model_raw["n_embd"]),
        dropout=float(model_raw.get("dropout", 0.0)),
        bias=bool(model_raw.get("bias", False)),
        norm=str(model_raw.get("norm", "rmsnorm")),
        pos_encoding=str(model_raw.get("pos_encoding", "rope")),
        rope_theta=float(model_raw.get("rope_theta", 10000.0)),
        tie_embeddings=bool(model_raw.get("tie_embeddings", True)),
        mlp=str(model_raw.get("mlp", "dense")),
        ffn=str(model_raw.get("ffn", "gelu")),
        ffn_hidden_size=int(model_raw.get("ffn_hidden", 0)),
        router=str(model_raw.get("router", "switch")),
        n_experts=int(model_raw.get("n_experts", 4)),
        n_shared_experts=int(model_raw.get("n_shared_experts", 0)),
        n_dense_layers=int(model_raw.get("n_dense_layers", 0)),
        moe_top_k=int(model_raw.get("moe_top_k", 1)),
        moe_aux_weight=float(model_raw.get("moe_aux_weight", 0.01)),
        capacity_factor=float(model_raw.get("capacity_factor", 0.0)),
        router_jitter=float(model_raw.get("router_jitter", 0.01)),
    )
    scale_name = scale if scale is not None else str(raw.get("scale", "teaching"))
    try:
        spec = get_scale(scale_name)
        model = apply_scale(model, scale_name)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    model.validate(require_vocab=model.vocab_size > 0)
    train = TrainConfig(
        batch_size=int(train_raw["batch_size"]),
        grad_accum=int(train_raw.get("grad_accum", 1)),
        max_steps=int(train_raw["max_steps"]),
        eval_interval=int(train_raw["eval_interval"]),
        eval_batches=int(train_raw["eval_batches"]),
        log_interval=int(train_raw.get("log_interval", 10)),
        lr=float(train_raw["lr"]),
        min_lr=float(train_raw["min_lr"]),
        warmup_steps=int(train_raw.get("warmup_steps", 0)),
        weight_decay=float(train_raw.get("weight_decay", 0.1)),
        betas=(float(betas[0]), float(betas[1])),
        grad_clip=float(train_raw.get("grad_clip", 1.0)),
    )
    if train.grad_accum < 1 or train.batch_size < 1 or train.max_steps < 1:
        raise ConfigError("batch_size, grad_accum, and max_steps must be >= 1")
    if not 0.0 < float(data_raw.get("train_frac", 0.9)) < 1.0:
        raise ConfigError("data.train_frac must be between 0 and 1")
    tokenizer_name = str(data_raw.get("tokenizer", "char"))
    if tokenizer_name not in ("char", "deepseek"):
        raise ConfigError("data.tokenizer must be 'char' or 'deepseek'")
    run_name = str(raw.get("run_name", file.stem))
    out_dir = str(raw.get("out_dir", f"runs/{file.stem}"))
    # A production profile must not overwrite the teaching run directory.
    # 生产规模的报告不要覆盖教学运行的目录。
    if spec.kind == "production":
        suffix = "_" + scale_name
        if not run_name.endswith(suffix):
            run_name += suffix
        if not out_dir.endswith(suffix):
            out_dir += suffix
    return RunConfig(
        run_name=run_name,
        seed=int(raw.get("seed", 1337)),
        device=str(raw.get("device", "auto")),
        dtype=dtype,
        model=model,
        data_path=str(data_raw["path"]),
        train_frac=float(data_raw.get("train_frac", 0.9)),
        train=train,
        temperature=float(infer_raw.get("temperature", 1.0)),
        top_k=int(infer_raw.get("top_k", 0)),
        max_new_tokens=int(infer_raw.get("max_new_tokens", 64)),
        out_dir=out_dir,
        scale=scale_name,
        tokenizer=tokenizer_name,
        tokenizer_path=str(data_raw.get("tokenizer_path", "data/deepseek-v3/tokenizer.json")),
    )


def run_config_to_dict(cfg: RunConfig) -> dict:
    payload = asdict(cfg)
    payload["train"]["betas"] = list(cfg.train.betas)
    return payload


def _section(raw: dict, key: str) -> dict:
    section = raw.get(key)
    if not isinstance(section, dict):
        raise ConfigError(f"missing config section '{key}'")
    return section
