"""Losses. Stage A is token cross-entropy. Later stages add terms; the trainer does not change.

中文: 损失。阶段 A 只有 token 交叉熵。后面的阶段往 ``aux`` 里加项，训练循环不变。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def token_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over every token in the batch.

    ``logits`` is ``(B, T, V)`` and ``targets`` is ``(B, T)``. Targets are
    already the next character. ``ignore_index=-1`` is reserved so a later
    padded batch can drop positions without a new loss function.

    中文: batch 里每个 token 的平均交叉熵。

    ``logits`` 是 ``(B, T, V)``，``targets`` 是 ``(B, T)``。
    targets 已经是下一个字符。``ignore_index=-1`` 留给以后的 padding，
    到时候不用换损失函数。
    """
    # Step 1. Flatten the time axis into the batch axis.
    # (B, T, V) becomes (B*T, V): one row per token, one column per vocabulary item.
    # (B, T) becomes (B*T,): the correct class index for that row.
    # 第 1 步. 把时间维折进 batch 维。
    # (B, T, V) 变成 (B*T, V)：一行一个 token，一列一个词表项。
    # (B, T) 变成 (B*T,)：这一行的正确类别。
    vocab = logits.size(-1)
    flat_logits = logits.reshape(-1, vocab)
    flat_targets = targets.reshape(-1)

    # Step 2. Cross-entropy = -log softmax(logits)[target], averaged over tokens.
    # ignore_index=-1 lets a future padded batch drop positions without a new function.
    # Do not shift targets here. get_batch already set target[t] = token[t + 1].
    # Shifting again would train the model to predict two characters ahead.
    # 第 2 步. 交叉熵 = -log softmax(logits)[正确类别]，再对所有 token 取平均。
    # ignore_index=-1 是留给以后的 padding 的，到时候不用新写一个损失函数。
    # 不要在这里错位。get_batch 已经让 target[t] = token[t + 1]。
    # 再错一次，模型就会去预测后面第二个字符。
    return F.cross_entropy(flat_logits, flat_targets, ignore_index=-1)


def total_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    aux: dict[str, tuple[torch.Tensor, float]] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Cross-entropy plus optional weighted extras.

    ``aux`` maps a name to ``(value, weight)``. Stage B passes the router's
    load-balance loss here under the name ``balance``. Stage C can pass a
    multi-token-prediction loss the same way. The returned ``parts`` are
    detached, for logs only.

    中文: 交叉熵，加上可选的加权附加项。

    ``aux`` 把名字映射到 ``(值, 权重)``。阶段 B 用名字 ``balance`` 把路由器的
    负载均衡损失从这里传进来。阶段 C 的多 token 预测损失也走同一条路。
    返回的 ``parts`` 已经 detach，只给日志用。
    """
    ce = token_cross_entropy(logits, targets)
    loss = ce
    parts: dict[str, torch.Tensor] = {"ce": ce.detach()}
    if aux:
        for name, (value, weight) in aux.items():
            loss = loss + weight * value
            parts[name] = value.detach()
    parts["loss"] = loss.detach()
    return loss, parts
