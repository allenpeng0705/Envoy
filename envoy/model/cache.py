"""KV cache: the inference memory of past keys and values.

中文: KV cache，推理时记下的历史 Key 和 Value。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class KVCache:
    """One (K, V) pair per layer, plus how many tokens have been fed.

    English: Keys are stored *after* RoPE. A later step must not rotate
    them again. ``n_seen`` is both the cache length before cropping and
    the absolute position id of the next token. Training never builds one
    of these; the cache is not a gradient path (``write`` detaches).

    中文: Key 是在 RoPE 之后存的，之后的步不能再转一次。
    ``n_seen`` 既是裁剪前写入过的 token 数，也是下一个 token 的绝对位置。
    训练不会创建它。``write`` 会 detach，缓存不参与反传。
    """

    keys: list[torch.Tensor | None]
    values: list[torch.Tensor | None]
    n_seen: int = 0

    @classmethod
    def empty(cls, n_layer: int) -> KVCache:
        return cls(keys=[None] * n_layer, values=[None] * n_layer, n_seen=0)

    def reset(self) -> None:
        for i in range(len(self.keys)):
            self.keys[i] = None
            self.values[i] = None
        self.n_seen = 0

    def write(self, layer: int, key: torch.Tensor, value: torch.Tensor, block_size: int) -> None:
        """Append this step's K and V. Drop the oldest tokens past ``block_size``.

        Shapes are ``(batch, n_head, time, head_dim)``. Time is dim 2.
        形状是 ``(batch, n_head, time, head_dim)``，时间在第 2 维。
        """
        # Step 1. Detach. The cache is an inference buffer. Keeping the graph
        # would make each new token a function of every previous token's
        # activations and the memory would grow without bound.
        # 第 1 步. detach。缓存是推理用的缓冲区。如果留着计算图，
        # 每个新 token 都会依赖之前所有 token 的激活，显存会无限涨。
        key = key.detach()
        value = value.detach()

        # Step 2. Append along time, which is dim 2: (B, n_head, T, head_dim).
        # 第 2 步. 沿时间维拼接，时间是第 2 维：(B, n_head, T, head_dim)。
        prev_k = self.keys[layer]
        prev_v = self.values[layer]
        if prev_k is not None and prev_v is not None:
            if prev_k.size(0) != key.size(0):
                raise ValueError(
                    f"KV cache batch {prev_k.size(0)} does not match the new batch {key.size(0)}"
                )
            key = torch.cat([prev_k, key], dim=2)
            value = torch.cat([prev_v, value], dim=2)

        # Step 3. If the memory is longer than the trained window, drop the oldest
        # tokens. RoPE already baked absolute positions into K, so keeping the
        # tail keeps the angles. This is a sliding window, not a new position id.
        # 第 3 步. 记忆比训练窗口更长时，丢掉最老的 token。
        # RoPE 已经把绝对位置写进 K，留下尾部就留下了角度。
        # 这是滑动窗口，不是把位置编号重新从 0 开始。
        if key.size(2) > block_size:
            key = key[:, :, -block_size:, :]
            value = value[:, :, -block_size:, :]
        self.keys[layer] = key
        self.values[layer] = value
