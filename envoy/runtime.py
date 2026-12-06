"""Device choice and seeding. Shared by train and infer so a run is repeatable.

中文: 设备和随机种子。训练和推理共用，同一次运行可以复现。
"""

from __future__ import annotations

import random

import torch


def pick_device(name: str) -> torch.device:
    """``auto`` is CUDA, then Apple MPS, then CPU.

    中文: ``auto`` 的顺序是 CUDA，然后 Apple MPS，最后 CPU。
    """
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
