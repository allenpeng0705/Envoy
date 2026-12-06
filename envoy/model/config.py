"""Widths, depth, and the two stage-A recipes (modern block, or nanoGPT's block).

中文: 宽度、深度，以及阶段 A 的两套积木：面向后续 DeepSeek 的现代块，或 nanoGPT 的块。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Architecture switches. Stage B adds the MoE fields; dense configs ignore them.

    English: ``mlp: dense`` is stage A. ``mlp: moe`` swaps only the feed-forward.
    Attention fields stay as they were.

    中文: ``mlp: dense`` 是阶段 A。``mlp: moe`` 只换前馈网络。
    注意力的字段保持原样。
    """

    vocab_size: int = 0
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    # False matches LLaMA / DeepSeek. True matches GPT-2 / nanoGPT.
    # False 贴近 LLaMA / DeepSeek。True 贴近 GPT-2 / nanoGPT。
    bias: bool = False
    # "rmsnorm" (default) or "layernorm" (nanoGPT).
    norm: str = "rmsnorm"
    # "rope" (default) or "learned" absolute positions (nanoGPT's wpe).
    # "rope" 是默认。 "learned" 是 nanoGPT 的绝对位置表。
    pos_encoding: str = "rope"
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    # "dense" is one MLP. "moe" is a router plus n_experts copies of that MLP.
    # "dense" 是一个 MLP。"moe" 是一个路由器加上 n_experts 份同样的 MLP。
    mlp: str = "dense"
    # "gelu" is the GPT-2 / baseline expansion. "swiglu" is the gated feed-forward
    # Qwen, LLaMA, and DeepSeek use. The hidden width shrinks so the parameter
    # count stays the same. See ffn_hidden.
    # "gelu" 是 GPT-2 / 基线的扩展。"swiglu" 是 Qwen、LLaMA、DeepSeek 用的门控前馈。
    # 隐层宽度会缩小，好让参数量保持不变。见 ffn_hidden。
    ffn: str = "gelu"
    # 0 uses the formula in ffn_hidden. A positive value is the width of every
    # feed-forward, dense or expert. DeepSeek's experts are much narrower than 4C.
    # 0 表示用 ffn_hidden 里的公式。正数则是每个前馈（稠密或专家）的宽度。
    # DeepSeek 的专家比 4C 窄得多。
    ffn_hidden_size: int = 0
    # "switch" is the only router today. The name is the extension point.
    # 目前只有 "switch" 这一种路由器。这个名字是以后的扩展点。
    router: str = "switch"
    n_experts: int = 4
    moe_top_k: int = 1
    # Experts that every token runs, added on top of the routed ones. 0 keeps
    # the Switch baseline. DeepSeek uses 1.
    # 每个 token 都会跑的专家，加在被路由的专家之上。0 就是 Switch 基线。DeepSeek 用 1。
    n_shared_experts: int = 0
    # First layers stay a single MLP when mlp is moe. 0 means every layer routes.
    # mlp 为 moe 时，开头这几层仍是单个 MLP。0 表示每一层都路由。
    n_dense_layers: int = 0
    # Switch paper uses 0.01. The balance term itself is about 1 when healthy.
    # Switch 论文用 0.01。均衡项在健康时大约是 1。
    moe_aux_weight: float = 0.01
    # 0 means every dispatched token runs. Switch's usual value is about 1.25.
    # 0 表示每个被分配的 token 都跑。Switch 常用的值大约是 1.25。
    capacity_factor: float = 0.0
    # Noise on the router input during training. 0.01 is the Switch default.
    # 训练时加在路由器输入上的噪声。0.01 是 Switch 的默认值。
    router_jitter: float = 0.01

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def ffn_hidden(self) -> int:
        """Width of the feed-forward hidden layer.

        GELU uses ``4 * n_embd``, two matrices. SwiGLU uses three matrices, so
        the hidden width is the integer nearest ``8 * n_embd / 3``. At the
        teaching width 384 that is 1024, and the parameter count matches GELU.
        ``ffn_hidden_size`` overrides either formula.

        中文: 前馈隐层的宽度。

        GELU 用 ``4 * n_embd``，两张矩阵。SwiGLU 用三张矩阵，所以隐层宽取
        最接近 ``8 * n_embd / 3`` 的整数。教学宽度 384 时这是 1024，参数量和 GELU 相同。
        ``ffn_hidden_size`` 会盖过这两个公式。
        """
        if self.ffn_hidden_size > 0:
            return self.ffn_hidden_size
        if self.ffn == "gelu":
            return 4 * self.n_embd
        if self.ffn == "swiglu":
            return (16 * self.n_embd + 3) // 6
        raise ValueError("ffn must be 'gelu' or 'swiglu'")

    def validate(self, require_vocab: bool = True) -> None:
        if self.n_layer < 1:
            raise ValueError("n_layer must be >= 1")
        if self.n_head < 1:
            raise ValueError("n_head must be >= 1")
        if self.n_embd < 1 or self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.block_size < 2:
            raise ValueError("block_size must be >= 2")
        if self.dropout < 0 or self.dropout >= 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.norm not in ("rmsnorm", "layernorm"):
            raise ValueError("norm must be 'rmsnorm' or 'layernorm'")
        if self.pos_encoding not in ("rope", "learned"):
            raise ValueError("pos_encoding must be 'rope' or 'learned'")
        if self.pos_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError(
                "RoPE rotates pairs of features, so head_dim = n_embd / n_head must be even"
            )
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if self.mlp not in ("dense", "moe"):
            raise ValueError("mlp must be 'dense' or 'moe'")
        if self.ffn not in ("gelu", "swiglu"):
            raise ValueError("ffn must be 'gelu' or 'swiglu'")
        if self.ffn_hidden_size < 0:
            raise ValueError("ffn_hidden_size must be >= 0")
        if self.router not in ("switch",):
            raise ValueError("router must be 'switch'")
        if self.n_shared_experts < 0:
            raise ValueError("n_shared_experts must be >= 0")
        if self.n_dense_layers < 0:
            raise ValueError("n_dense_layers must be >= 0")
        if self.mlp == "moe":
            if self.n_experts < 2:
                raise ValueError("n_experts must be >= 2")
            if not 1 <= self.moe_top_k <= self.n_experts:
                raise ValueError("moe_top_k must be between 1 and n_experts")
            if self.capacity_factor < 0:
                raise ValueError("capacity_factor must be >= 0")
            if self.moe_aux_weight < 0:
                raise ValueError("moe_aux_weight must be >= 0")
            if self.router_jitter < 0 or self.router_jitter >= 1:
                raise ValueError("router_jitter must be in [0, 1)")
            if self.n_dense_layers >= self.n_layer:
                raise ValueError("n_dense_layers must be < n_layer when mlp is moe")
        if require_vocab and self.vocab_size < 1:
            raise ValueError(
                "vocab_size is set from the tokenizer before the model is built"
            )
