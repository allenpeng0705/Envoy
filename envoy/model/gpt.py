"""Dense decoder-only Transformer. Stage A of Envoy.

Forward, in order:

    token ids (B, T)
      -> token embedding (B, T, C)
      -> add learned positions, or leave position to RoPE inside attention
      -> dropout
      -> N residual blocks
      -> final norm
      -> LM head (B, T, vocab)

The data loader places the *next* character in ``targets``. This module does
not shift the sequence. Logit ``[b, t]`` is the distribution of the token that
follows input token ``[b, t]``.

nanoGPT names the embedding ``wte`` and the position table ``wpe``, and it
always adds learned positions. The default here is RoPE and RMSNorm, which is
the block DeepSeek starts from. ``configs/a_gpt_nanogpt.yaml`` turns the
nanoGPT choices back on (LayerNorm, learned positions, biases).

中文: 稠密的、只有解码器的 Transformer。Envoy 的阶段 A。

前向顺序:

    token 编号 (B, T)
      -> token embedding (B, T, C)
      -> 加上学习到的位置，或者把位置留给注意力里的 RoPE
      -> dropout
      -> N 个残差块
      -> 最终归一化
      -> 语言模型头 (B, T, vocab)

数据加载器把 *下一个* 字符放进 ``targets``。这个模块自己不错位。
``[b, t]`` 位置的 logit 是输入 token ``[b, t]`` 的下一个 token 的分布。

nanoGPT 把 embedding 叫做 ``wte``、位置表叫做 ``wpe``，并且总是加上学习到的位置。
这里的默认是 RoPE 和 RMSNorm，也就是 DeepSeek 起步的那种块。
``configs/a_gpt_nanogpt.yaml`` 把 nanoGPT 的选择打开（LayerNorm、学习位置、bias）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from envoy.model.blocks import Block, build_norm, residual_proj_std
from envoy.model.cache import KVCache
from envoy.model.config import ModelConfig


@dataclass
class ForwardResult:
    """Logits, the cache, and any auxiliary loss the block produced.

    ``aux`` is what ``total_loss`` adds. ``expert_counts`` has shape
    ``(n_layer, n_experts)`` for a MoE model and is None for a dense one.

    中文: logits、缓存，以及块交出来的附加损失。

    ``aux`` 交给 ``total_loss`` 去加。MoE 的 ``expert_counts`` 形状是
    ``(n_layer, n_experts)``，稠密模型则是 None。
    """

    logits: torch.Tensor
    cache: KVCache | None
    aux: dict | None = None
    expert_counts: torch.Tensor | None = None


class GPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate(require_vocab=True)
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        # Learned positions are a table of shape (block_size, C), added to the
        # token vectors. RoPE does not allocate this table.
        # 学习到的位置是一张 (block_size, C) 的表，加到 token 向量上。RoPE 不分配这张表。
        self.pos_emb = (
            nn.Embedding(config.block_size, config.n_embd)
            if config.pos_encoding == "learned"
            else None
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            Block(config, layer_idx=i) for i in range(config.n_layer)
        )
        self.ln_f = build_norm(config.norm, config.n_embd, config.bias)
        # No bias on the LM head. With weight tying the head's matrix is the
        # embedding table, and an embedding has no bias to share.
        # 语言模型头不加 bias。权重绑定时，这个矩阵就是 embedding 表，而 embedding 没有 bias 可共享。
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Tie before init so both modules write the same storage. The token
        # table then *is* the output projection: the row that means "the" as an
        # input is also the row that scores "the" as a prediction. nanoGPT does this.
        # 先绑定再初始化，两个模块写的是同一块存储。token 表就是输出投影：
        # 作为输入表示 “the” 的那一行，也是预测 “the” 时打分的那一行。nanoGPT 同样如此。
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # Step 1 of init. Every matrix ~ N(0, 0.02), every bias 0.
        # 0.02 is the GPT-2 / nanoGPT scale. It keeps early logits from saturating
        # the softmax while still being large enough to learn.
        # 初始化第 1 步. 每个矩阵 ~ N(0, 0.02)，每个 bias 为 0。
        # 0.02 是 GPT-2 / nanoGPT 的尺度。它让一开始的 logits 不至于把 softmax 打饱和，
        # 同时又大到学得动。
        self.apply(self._init_weights)

        # Step 2 of init. Residual output projections get a smaller std,
        # 0.02 / sqrt(2 * n_layer). Each block adds two random branches;
        # without this shrink the stream's variance grows with depth.
        # The name c_proj is the GPT-2 name both the attention and the MLP use.
        # 初始化第 2 步. 残差输出投影用更小的标准差 0.02 / sqrt(2 * n_layer)。
        # 每个块会加上两条随机支路；不缩小的话，残差流的方差会随深度变大。
        # c_proj 是 GPT-2 的名字，注意力和 MLP 的输出投影都叫这个。
        proj_std = residual_proj_std(config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=proj_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> ForwardResult:
        if idx.ndim != 2:
            raise ValueError(f"idx must have shape (batch, time), got {tuple(idx.shape)}")
        _b, t = idx.shape
        if t < 1:
            raise ValueError("idx must contain at least one token")
        if t > self.config.block_size:
            raise ValueError(
                f"sequence length {t} exceeds block_size {self.config.block_size}. "
                "Crop the window before calling the model."
            )

        # Step 1. Position of the first token in this call.
        # Training always starts at 0. Decoding with a cache continues at n_seen,
        # which is how many tokens have already been written into K and V.
        # 第 1 步. 这次调用里第一个 token 的位置。
        # 训练总是从 0 开始。带缓存的解码从 n_seen 继续，
        # n_seen 就是已经写进 K、V 的 token 数。
        pos0 = 0 if cache is None else cache.n_seen

        # Step 2. Look up a learned vector for each token id.
        # idx is (B, T) of integers. tok_emb.weight is (vocab, C).
        # x is (B, T, C): the residual stream at the start of the network.
        # From here until the LM head, every tensor on that stream is (B, T, C).
        # 第 2 步. 给每个 token 编号查一个学出来的向量。
        # idx 是 (B, T) 的整数。tok_emb.weight 是 (vocab, C)。
        # x 是 (B, T, C)，也就是网络入口处的残差流。
        # 从这里到语言模型头，这条流上的每个张量都是 (B, T, C)。
        x = self.tok_emb(idx)

        # Step 3. Add absolute positions only for the nanoGPT-style config.
        # The default (RoPE) leaves x as token content and rotates Q and K
        # inside attention. Adding both would count position twice.
        # 第 3 步. 只有 nanoGPT 那种配置才加上绝对位置。
        # 默认的 RoPE 让 x 只表示 token 内容，位置留给注意力里对 Q、K 的旋转。
        # 两种一起加，位置就被算了两次。
        if self.pos_emb is not None:
            if pos0 + t > self.config.block_size:
                raise ValueError(
                    "learned positions exist only for "
                    f"0..{self.config.block_size - 1}, got {pos0}..{pos0 + t - 1}. "
                    "Crop the context, or use pos_encoding: rope."
                )
            positions = torch.arange(pos0, pos0 + t, device=idx.device)
            x = x + self.pos_emb(positions)

        # Step 4. Dropout on the embedding. The dropout inside each block is
        # separate and sits on the branch output, not on the skip connection.
        # 第 4 步. 对 embedding 做 dropout。块里面的 dropout 是另一处，
        # 打在支路输出上，不打在旁路上。
        x = self.drop(x)

        # Step 5. One pass through each layer. The layers do not share weights.
        # Stage D will tie a middle slice of these and run that slice K times.
        # pos0 is the same at every depth: position belongs to the token, not the layer.
        # A MoE layer also returns a balance loss. Those are averaged so the
        # coefficient in the config means the same thing at 6 layers and at 12.
        # 第 5 步. 每一层走一遍。层与层不共享权重。
        # 阶段 D 会把中间一段绑成同一套权重，并重复跑 K 次。
        # 每一层的 pos0 都相同：位置属于 token，不属于层。
        # MoE 层还会交回一个均衡损失。这里对它们取平均，这样配置里的系数
        # 在 6 层和 12 层时意思相同。
        balances = []
        expert_rows = []
        for layer_idx, block in enumerate(self.blocks):
            x, balance, expert_counts = block(x, cache=cache, layer_idx=layer_idx, pos0=pos0)
            if balance is not None:
                balances.append(balance)
                expert_rows.append(expert_counts)

        # Step 6. Final norm, then project to the vocabulary.
        # (B, T, C) -> (B, T, vocab). Logit [b, t, v] scores the claim
        # "the token after input t is vocabulary item v".
        # The data loader, not this line, is what makes "after" true.
        # 第 6 步. 最后一次归一化，再投影到词表。
        # (B, T, C) -> (B, T, vocab)。logit [b, t, v] 表示
        # “输入 t 的下一个 token 是词表第 v 项”的分数。
        # 让“下一个”成立的是数据加载器，不是这一行。
        x = self.ln_f(x)
        logits = self.lm_head(x)

        # Step 7. Advance the cache clock once per forward, not once per layer.
        # Inside the layer loop, layer 2 would think these tokens were already consumed.
        # 第 7 步. 每次前向只把缓存时钟拨一次，不是每一层拨一次。
        # 如果放在层循环里，第 2 层会以为这些 token 已经被消费过。
        if cache is not None:
            cache.n_seen = pos0 + t
        aux = None
        expert_counts = None
        if balances:
            aux = {
                "balance": (torch.stack(balances).mean(), self.config.moe_aux_weight),
            }
            expert_counts = torch.stack(expert_rows, dim=0)
        return ForwardResult(
            logits=logits, cache=cache, aux=aux, expert_counts=expert_counts
        )

    def num_params(self) -> int:
        """Stored parameters. Tied embeddings are counted once.

        中文: 实际存下来的参数。绑定的 embedding 只算一次。
        """
        return sum(p.numel() for p in self.parameters())

    def active_params(self) -> int:
        """Parameters a single token actually multiplies.

        A dense model uses every weight, so this equals ``num_params``.
        A top-k MoE token uses k expert copies out of ``n_experts``. The idle
        copies are subtracted here. The router is small and always active,
        so it stays in the count. That is why active parameters sit just
        above the dense model, while stored parameters are much larger.

        中文: 一个 token 真正会去乘的参数。

        稠密模型用到每一个权重，所以它等于 ``num_params``。
        top-k 的 MoE token 在 ``n_experts`` 份专家里只用 k 份。闲着的那些在这里减掉。
        路由器很小，而且每次都用，所以留在计数里。因此活跃参数只比稠密模型多一点点，
        存下来的参数则大得多。
        """
        idle = 0
        for block in self.blocks:
            counter = getattr(block.mlp, "inactive_params", None)
            if counter is not None:
                idle += counter()
        return self.num_params() - idle

    def flops_n(self) -> int:
        """``N`` in the ``6N`` training-FLOP estimate.

        Includes the tied token embedding, because those weights are the LM
        head. Excludes a learned position table. Uses ``active_params`` rather
        than the stored count, so idle MoE experts do not inflate the FLOP
        estimate. On a dense model the two counts are the same.

        中文: 包含绑定的 token embedding，因为那组权重就是语言模型头。
        不包含学习到的位置表。用的是 ``active_params`` 而不是存下来的总数，
        这样闲置的 MoE 专家不会把 FLOP 估计抬高。稠密模型里这两个数相同。
        """
        n = self.active_params()
        if self.pos_emb is not None:
            n -= self.pos_emb.weight.numel()
        return n
