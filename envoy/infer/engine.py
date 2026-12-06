"""Greedy or sampled generation. The KV cache is the fast path; recomputing is the check.

nanoGPT's ``sample.py`` re-forwards the whole context on every new token.
That is ``use_cache=False`` here. ``use_cache=True`` feeds only the new token
after the first window and must produce the same next-token choice when the
sampler is greedy, because the attention math is the same.

中文: 贪心或抽样生成。KV cache 是快路径；整段重算是用来核对的路径。

nanoGPT 的 ``sample.py`` 每来一个新 token 都把整段上下文重新前向一次。
这里的 ``use_cache=False`` 就是那样。``use_cache=True`` 在第一段窗口之后
只送入新 token。采样如果是贪心的，两条路径必须选出同一个 token，
因为注意力的数学是一样的。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from envoy.model.cache import KVCache
from envoy.model.gpt import GPT


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    greedy: bool = False,
    use_cache: bool = True,
) -> torch.Tensor:
    """Append ``max_new_tokens`` to ``idx`` of shape ``(batch, time)``.

    The returned tensor still starts with the original prompt. Tokens that
    fell off the left of the context window are not deleted from this tensor;
    they are only dropped from the conditioning window.

    中文: 在形状 ``(batch, time)`` 的 ``idx`` 后面接上 ``max_new_tokens`` 个 token。

    返回的张量仍以原来的提示开头。滑出上下文窗口左边的 token 不会从这张张量里删掉，
    它们只是不再作为条件。
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if idx.ndim != 2 or idx.size(1) < 1:
        raise ValueError("idx must have shape (batch, time) with time >= 1")
    if not greedy and temperature <= 0:
        raise ValueError("temperature must be positive")

    was_training = model.training
    model.eval()
    try:
        if max_new_tokens == 0:
            return idx
        block = model.config.block_size
        cache = KVCache.empty(model.config.n_layer) if use_cache else None
        next_id = None
        for step in range(max_new_tokens):
            # Step 1. Logits at the last position of the conditioning window.
            # Those logits are the distribution of the next token.
            # 第 1 步. 取条件窗口最后一个位置的 logits。
            # 它们就是下一个 token 的分布。
            logits = _step_logits(model, idx, cache, use_cache, block, next_id, step)

            # Step 2. Turn that row into one token id.
            # 第 2 步. 把这一行变成一个 token 编号。
            next_id = pick_token(logits, temperature=temperature, top_k=top_k, greedy=greedy)

            # Step 3. Append it. The next iteration reads this id, not the whole prompt.
            # 第 3 步. 接上去。下一轮读的是这个编号，不是整段提示。
            idx = torch.cat([idx, next_id], dim=1)
        return idx
    finally:
        model.train(was_training)


def _step_logits(model, idx, cache, use_cache, block, next_id, step):
    if not use_cache:
        # Recompute path. Same crop as nanoGPT: only the last block_size tokens.
        # 重算路径。和 nanoGPT 一样只取最后 block_size 个 token。
        window = idx if idx.size(1) <= block else idx[:, -block:]
        return model(window).logits[:, -1, :]

    learned = model.config.pos_encoding == "learned"
    # Learned positions have no row at index block_size. When the window is
    # full, drop the cache and recompute the tail so positions are 0..block-1 again.
    # RoPE can keep going: the cache itself slides, and angles stay in K.
    # 学习到的位置没有下标 block_size 那一行。窗口满了就丢掉缓存，重算尾部，
    # 让位置重新落在 0..block-1。RoPE 可以继续：缓存自己滑动，角度已经写在 K 里。
    if learned and cache.n_seen >= block:
        cache.reset()
        window = idx[:, -block:]
        return model(window, cache=cache).logits[:, -1, :]

    if step == 0 or cache.n_seen == 0:
        # Prefill. A prompt longer than the window contributes only its tail.
        # 预填充。比窗口更长的提示只贡献它的尾部。
        window = idx if idx.size(1) <= block else idx[:, -block:]
        return model(window, cache=cache).logits[:, -1, :]

    # Decode. One new token. Q has length 1 and may see every cached key.
    # 解码。一个新 token。Q 的长度是 1，可以看见缓存里的每一个 key。
    return model(next_id, cache=cache).logits[:, -1, :]


def pick_token(logits: torch.Tensor, temperature: float, top_k: int | None, greedy: bool) -> torch.Tensor:
    """Choose the next id from logits of shape ``(batch, vocab)``.

    中文: 从形状 ``(batch, vocab)`` 的 logits 里选下一个编号。
    """
    if greedy:
        # Argmax. No RNG, so the cache path and the recompute path can be compared bit for bit
        # only if their logits agree. Small numeric noise can still flip a tie.
        # 取最大的一项。不用随机数，所以缓存路径和重算路径可以对比。
        # 只有 logits 一致时选择才一致。数值上的细小差别仍可能在打平的时候翻面。
        return torch.argmax(logits, dim=-1, keepdim=True)

    # Step 1. Temperature. Dividing by T < 1 sharpens the distribution; T > 1 flattens it.
    # 第 1 步. 温度。除以小于 1 的 T 会让分布更尖；T 大于 1 会让分布更平。
    logits = logits / temperature

    # Step 2. Optional top-k. Everything outside the k largest scores becomes -inf
    # and then probability 0. This is nanoGPT's sampler.
    # 第 2 步. 可选的 top-k。不在最大的 k 个分数里的项变成 -inf，概率随后就是 0。
    # 这是 nanoGPT 的采样器。
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        cutoff = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))

    # Step 3. Softmax, then draw one index per batch row.
    # 第 3 步. Softmax，再给 batch 里的每一行抽一个下标。
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
