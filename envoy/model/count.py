"""Parameter arithmetic for a config, without allocating the weights.

The same additions as ``GPT.num_params`` and ``GPT.active_params``. Production
scales are too large to construct, so the profile uses this count. A test
checks it against a real tiny module.

中文: 按配置做参数加法，不分配权重。

加法和 ``GPT.num_params``、``GPT.active_params`` 相同。生产规模大到建不出模块，
所以性能报告用这个计数。测试会拿一个真实的小模块来对。
"""

from __future__ import annotations

from envoy.model.config import ModelConfig


def _linear(in_features: int, out_features: int, bias: bool) -> int:
    return in_features * out_features + (out_features if bias else 0)


def _norm(config: ModelConfig) -> int:
    # RMSNorm is a scale only. LayerNorm adds a bias when the config asks for one.
    # RMSNorm 只有缩放。LayerNorm 在配置要求时再加一份 bias。
    if config.norm == "rmsnorm":
        return config.n_embd
    if config.norm == "layernorm":
        return config.n_embd * (2 if config.bias else 1)
    raise ValueError(f"unknown norm {config.norm}")


def _mlp(config: ModelConfig) -> int:
    hidden = config.ffn_hidden()
    up = _linear(config.n_embd, hidden, config.bias)
    down = _linear(hidden, config.n_embd, config.bias)
    # SwiGLU adds a gate of the same shape as the up projection.
    # SwiGLU 多一个门，形状和向上的投影相同。
    gate = up if config.ffn == "swiglu" else 0
    return up + gate + down


def parameter_counts(config: ModelConfig) -> dict[str, int]:
    """Stored parameters, active parameters, and ``N`` in the ``6N`` estimate.

    中文: 存下来的参数、活跃参数，以及 ``6N`` 估计里的 ``N``。
    """
    config.validate(require_vocab=config.vocab_size > 0)
    channels = config.n_embd
    token_table = config.vocab_size * channels
    positions = config.block_size * channels if config.pos_encoding == "learned" else 0
    # A tied head is the token table. An untied head is a second matrix of that shape.
    # 绑定的头就是 token 表。不绑定则是同样形状的第二张矩阵。
    untied_head = 0 if config.tie_embeddings else token_table
    attention = _linear(channels, 3 * channels, config.bias) + _linear(channels, channels, config.bias)
    one_ffn = _mlp(config)
    dense_feed = _norm(config) + attention + _norm(config) + one_ffn
    if config.mlp == "dense":
        layer_stored = config.n_layer * dense_feed
        idle = 0
    else:
        # The first n_dense_layers stay one MLP. Each later layer has a gate,
        # routed experts, and shared experts. Shared experts always run, so
        # they are not idle. Idle copies are the routed experts a token skips.
        # 开头 n_dense_layers 层仍是一个 MLP。后面每一层有一个门、若干被路由的专家
        # 和共享专家。共享专家每次都跑，所以不算闲置。闲置的是一个 token 跳过的那些被路由专家。
        n_dense = config.n_dense_layers
        n_moe = config.n_layer - n_dense
        copies = config.n_experts + config.n_shared_experts
        moe_feed = channels * config.n_experts + copies * one_ffn
        moe_layer = _norm(config) + attention + _norm(config) + moe_feed
        layer_stored = n_dense * dense_feed + n_moe * moe_layer
        idle = n_moe * (config.n_experts - config.moe_top_k) * one_ffn
    stored = token_table + positions + untied_head + layer_stored + _norm(config)
    active = stored - idle
    return {
        "parameters": stored,
        "active_parameters": active,
        "flops_n": active - positions,
        "position_parameters": positions,
    }
