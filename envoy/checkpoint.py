"""Checkpoint IO. A run stores the model, the optimizer, the tokenizer, and the RNG.

English: ``torch.load`` is called with ``weights_only=False`` because the file
holds our config and tokenizer, not just tensors. Load only checkpoints you wrote.

中文: ``torch.load`` 使用 ``weights_only=False``，因为文件里除了张量还有配置和分词器。
只加载你自己写出的检查点。
"""

from __future__ import annotations

import random
from pathlib import Path

from dataclasses import asdict, fields

import torch

from envoy.model.config import ModelConfig
from envoy.model.gpt import GPT
from envoy.train.tokenizer import tokenizer_from_dict


def save_checkpoint(
    path: str | Path,
    model: GPT,
    optimizer: torch.optim.Optimizer | None,
    completed_steps: int,
    best_val: float,
    tokenizer,
    run_config: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    payload = {
        "model": model.state_dict(),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "completed_steps": completed_steps,
        "best_val": best_val,
        "model_config": _config_dict(model.config),
        "tokenizer": tokenizer.to_dict(),
        "run_config": run_config,
        "rng": rng,
    }
    torch.save(payload, path)


def load_training_state(path: str | Path, device: torch.device) -> dict:
    return torch.load(Path(path), map_location=device, weights_only=False)


def load_model(path: str | Path, device: torch.device) -> tuple[GPT, object, dict]:
    """Rebuild the GPT from a checkpoint and load its weights.

    中文: 从检查点重建 GPT 并载入权重。
    """
    payload = load_training_state(path, device)
    config = model_config_from_dict(payload["model_config"])
    model = GPT(config)
    model.load_state_dict(payload["model"])
    model.to(device)
    tokenizer = tokenizer_from_dict(payload["tokenizer"])
    return model, tokenizer, payload


def restore_rng(payload: dict) -> None:
    rng = payload.get("rng")
    if not rng:
        return
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"].cpu())
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def model_config_from_dict(payload: dict) -> ModelConfig:
    """Build a config, ignoring keys from a newer checkpoint and defaulting missing ones.

    A stage-A checkpoint has no MoE fields. Those stay at the dense defaults.

    中文: 建配置。新检查点里多出来的键忽略，缺的键用默认值。

    阶段 A 的检查点没有 MoE 字段。那些字段保持稠密模型的默认值。
    """
    allowed = {item.name for item in fields(ModelConfig)}
    return ModelConfig(**{key: value for key, value in payload.items() if key in allowed})


def _config_dict(config: ModelConfig) -> dict:
    return asdict(config)
