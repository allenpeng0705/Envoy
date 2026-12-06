"""Norms, RoPE, causal attention, and the MLP. One residual block ties them together.

English: nanoGPT keeps all of this in model.py. It is split here so stage B can
replace ``MLP`` and stage C can replace ``CausalSelfAttention`` without touching
the residual write ``x = x + sublayer(norm(x))``.

中文: nanoGPT 把这些都写在 model.py。这里拆开，是为了阶段 B 只替换 ``MLP``、
阶段 C 只替换 ``CausalSelfAttention``，残差写法 ``x = x + sublayer(norm(x))`` 不动。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from envoy.model.cache import KVCache
from envoy.model.config import ModelConfig


class RMSNorm(nn.Module):
    """Root-mean-square norm, the one LLaMA and DeepSeek use. No bias, no mean subtraction.

    中文: 均方根归一化，LLaMA 和 DeepSeek 用的那种。不减均值，也没有 bias。
    """

    def __init__(self, ndim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1. Remember the dtype the residual stream is using.
        # The squares below are computed in float32: in bf16, x^2 underflows and the
        # scale becomes garbage, so later layers see a drifting stream.
        # 第 1 步. 记住残差流现在的 dtype。
        # 下面的平方用 float32 算。bf16 里 x^2 会下溢，缩放就坏了，后面的层会看到漂掉的残差流。
        dtype = x.dtype
        x_fp = x.float()

        # Step 2. RMS = sqrt(mean(x^2) along the feature axis). keepdim keeps a trailing
        # 1 so the scale broadcasts over (B, T, C) instead of collapsing C.
        # eps stops a zero vector from dividing by zero.
        # 第 2 步. RMS = sqrt(沿特征维的 mean(x^2))。keepdim 留一个长度为 1 的维，
        # 这样缩放可以广播回 (B, T, C)，而不是把 C 消掉。eps 避免全零向量除以零。
        mean_square = x_fp.pow(2).mean(dim=-1, keepdim=True)

        # Step 3. rsqrt(mean_square + eps) is 1 / RMS. Multiplying by it makes the
        # vector's root-mean-square about 1. There is no mean subtraction: that is
        # the difference from LayerNorm.
        # 第 3 步. rsqrt 就是 1 / RMS。乘上它以后，向量的均方根大约是 1。
        # 这里不减均值，这就是它和 LayerNorm 的差别。
        scale = torch.rsqrt(mean_square + self.eps)

        # Step 4. A learned per-channel gain. Initialized to 1, so at step 0 this
        # layer is a pure RMS normalization. Cast back so the residual add stays
        # in the stream's dtype.
        # 第 4 步. 每个通道一个可学习的增益，初始是 1，所以第 0 步它只是纯 RMS 归一化。
        # 转回原来的 dtype，残差相加才不会混用两种浮点。
        return (x_fp * scale * self.weight.float()).to(dtype)


class LayerNorm(nn.Module):
    """LayerNorm with an optional bias, matching nanoGPT.

    PyTorch's ``nn.LayerNorm`` always has a bias parameter. nanoGPT wants
    ``bias=False`` to actually remove it, so the bias is either a parameter
    or ``None``.

    中文: 带可选 bias 的 LayerNorm，和 nanoGPT 一致。
    PyTorch 自带的 LayerNorm 总会有 bias。nanoGPT 的 ``bias=False`` 是真的删掉它，
    所以这里的 bias 要么是参数，要么是 ``None``。
    """

    def __init__(self, ndim: int, bias: bool, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1. Subtract the mean and divide by the standard deviation, per token,
        # across the C features. Then apply a learned weight and an optional bias.
        # nanoGPT uses this. The default Envoy block uses RMSNorm instead.
        # 第 1 步. 对每个 token，在 C 个特征上减均值、除标准差，再乘可学习的 weight，
        # 可选地加上 bias。nanoGPT 用的是这个。Envoy 默认的块用的是 RMSNorm。
        return F.layer_norm(x, (x.size(-1),), self.weight, self.bias, self.eps)


def build_norm(kind: str, ndim: int, bias: bool) -> nn.Module:
    if kind == "rmsnorm":
        return RMSNorm(ndim)
    if kind == "layernorm":
        return LayerNorm(ndim, bias=bias)
    raise ValueError(f"unknown norm {kind}")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swap the two halves and negate the first. This is the GPT-NeoX form of RoPE.

    中文: 前后两半对调，并给前一半取负。这是 GPT-NeoX 形式的 RoPE，不是 LLaMA 的相邻配对。
    """
    # Step 1. Cut the last axis in half. RoPE treats those halves as the two
    # components of a complex number (the GPT-NeoX layout, not LLaMA's adjacent pairs).
    # 第 1 步. 把最后一维切成两半。RoPE 把这两半当成一个复数的实部和虚部
    #（GPT-NeoX 的排法，不是 LLaMA 的相邻两两配对）。
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]

    # Step 2. Negate the second half and put it first: (x1, x2) -> (-x2, x1).
    # That is multiplication by i, which is what a 2D rotation needs besides cos/sin.
    # 第 2 步. 后一半取负，再放到前面：(x1, x2) -> (-x2, x1)。
    # 这相当于乘以虚数 i，二维旋转除了 cos/sin 还需要这一步。
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine and sine tables for ``positions``, shape ``(T, head_dim)``.

    Frequencies are ``theta ** (-2i / head_dim)``, the form from the RoPE paper
    as used by GPT-NeoX. Computed in float32, then cast to the activation dtype.

    中文: 给 ``positions`` 建 cos/sin 表，形状 ``(T, head_dim)``。
    频率是 ``theta ** (-2i / head_dim)``，即 RoPE 论文里 GPT-NeoX 用的形式。
    先用 float32 算，再转成激活的 dtype。
    """
    # Step 1. One frequency per pair of features.
    # Pair i rotates at theta ** (-2i / head_dim). Low pairs turn slowly
    # (they can tell far-apart tokens apart); high pairs turn quickly.
    # float32 because these exponents are tiny.
    # 第 1 步. 每一对特征一个频率。
    # 第 i 对的角速度是 theta ** (-2i / head_dim)。低频转得慢，能区分离得远的 token；
    # 高频转得快。指数很小，所以用 float32。
    pair_index = torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (pair_index / head_dim))

    # Step 2. Angle = position * frequency. Shape (T, head_dim/2).
    # 第 2 步. 角度 = 位置 × 频率。形状 (T, head_dim/2)。
    freqs = positions.float()[:, None] * inv_freq[None, :]

    # Step 3. Duplicate the angles so they line up with the two halves that
    # _rotate_half produces. Shape becomes (T, head_dim).
    # 第 3 步. 把角度复制一份，好和 _rotate_half 切出的两半对齐。形状变成 (T, head_dim)。
    emb = torch.cat((freqs, freqs), dim=-1)

    # Step 4. Cast to the activation dtype. The matmul that uses these stays in
    # the same dtype as Q and K.
    # 第 4 步. 转成激活的 dtype。后面和 Q、K 相乘时 dtype 才一致。
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``(B, n_head, T, head_dim)``.

    中文: 对形状 ``(B, n_head, T, head_dim)`` 的 ``x`` 做 RoPE。
    """
    # Step 1. cos/sin arrive as (T, head_dim). Add batch and head axes so they
    # broadcast over (B, n_head, T, head_dim). Every head at a given position
    # shares the same rotation; heads differ in Q and K, not in the angles.
    # 第 1 步. cos/sin 进来时是 (T, head_dim)。补上 batch 和 head 两维，才能广播到
    # (B, n_head, T, head_dim)。同一位置的每个头共用同一组角度；头和头的差别在 Q、K，不在角度。
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    # Step 2. The 2D rotation: x * cos + rotate_half(x) * sin.
    # Only Q and K are rotated. V is left alone, so "what is stored" does not
    # depend on position; "how we look it up" does.
    # 第 2 步. 二维旋转：x * cos + rotate_half(x) * sin。
    # 只旋转 Q 和 K，不旋转 V。于是“存的内容”不随位置变，“怎么去取”才随位置变。
    return x * cos + _rotate_half(x) * sin


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention that can only see the present token and its past.

    Tensor path, for one step of a training sequence:
        x            (B, T, C)
        c_attn(x)    (B, T, 3C)   then split into Q, K, V each (B, T, C)
        per head     (B, n_head, T, head_dim)
        scores       (B, n_head, T, T)   written out in _attend
        output       (B, T, C)

    With a KV cache, K and V are the cached past plus this step, so the score
    matrix is ``(T_new, T_past + T_new)`` rather than square. Q is only the new
    tokens. V is not rotated; only Q and K are.

    The score, mask, softmax, and value mix are written out in ``_attend``.
    nanoGPT uses the same formula and may hide it inside
    ``scaled_dot_product_attention``. nanoGPT has no cache: its sampler
    re-forwards the whole window every token. The cache is the stage-A addition.

    中文: 只能看见当前 token 和它左边的多头自注意力。

    训练时一条序列的张量:
        x            (B, T, C)
        c_attn(x)    (B, T, 3C)，再拆成 Q、K、V，各是 (B, T, C)
        每个头       (B, n_head, T, head_dim)
        分数         (B, n_head, T, T)，写在 _attend 里
        输出         (B, T, C)

    有 KV cache 时，K/V 是历史加上这一步，分数矩阵是 ``(T_new, T_past + T_new)``，
    不再是方阵。Q 只有新 token。只旋转 Q 和 K，不旋转 V。

    分数、掩码、softmax、对 V 的混合都写在 ``_attend`` 里。nanoGPT 用同一个公式，
    但可能把它藏进 ``scaled_dot_product_attention``。nanoGPT 没有 cache，
    它的 sample 每生成一个 token 都把整段窗口重新前向一次。
    cache 是阶段 A 加上的。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate(require_vocab=False)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.block_size = config.block_size
        self.dropout = config.dropout
        self.use_rope = config.pos_encoding == "rope"
        self.rope_theta = config.rope_theta
        # One matrix for Q, K, and V. Same fused projection as GPT-2 / nanoGPT (c_attn).
        # Output width is 3C because the three vectors are concatenated, then split.
        # Q、K、V 合成一个矩阵，和 GPT-2 / nanoGPT 的 c_attn 一样。
        # 输出宽度是 3C，因为三条向量先拼在一起，用的时候再切开。
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Mix the heads back into the residual width C. Also the tensor whose
        # init is scaled by 1/sqrt(2*n_layer), because this is a residual write.
        # 把各个头再混回残差宽度 C。它也是初始化要乘 1/sqrt(2*n_layer) 的那个张量，
        # 因为它的输出会直接加回残差流。
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
        pos0: int = 0,
    ) -> torch.Tensor:
        # Step 1. Name the shape. B = how many sequences, T = tokens in *this*
        # call (the whole window in training, often 1 token during decoding),
        # C = residual width = n_embd. C must equal n_head * head_dim.
        # 第 1 步. 读形状。B 是序列条数。T 是 *这一次* 的 token 数
        #（训练时是整段窗口，解码时常常是 1）。C 是残差宽度 n_embd，必须等于 n_head * head_dim。
        b, t, c = x.shape

        # Step 2. One linear map makes Q, K, and V.
        # (B, T, C) -> (B, T, 3C), then split into three (B, T, C) tensors.
        # Q asks, K is the address, V is the content. They start from the same
        # residual vector but have their own rows of c_attn.
        # 第 2 步. 一个线性层同时得到 Q、K、V。
        # (B, T, C) -> (B, T, 3C)，再切成三个 (B, T, C)。
        # Q 是提问，K 是地址，V 是内容。它们来自同一个残差向量，但用的是 c_attn 里不同的行。
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Step 3. Split channels into heads. This is a view, not a new parameter.
        # (B, T, C) -> (B, T, n_head, head_dim) -> (B, n_head, T, head_dim).
        # The transpose puts the head axis next to the batch so each head can
        # attend on its own (T, head_dim) matrices. Heads do not share scores.
        # Stage C's grouped-query attention will keep fewer K/V heads than Q heads.
        # That change has not been made: today every head has its own K and V.
        # 第 3 步. 把通道切成多个头。这是 view，没有新参数。
        # (B, T, C) -> (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)。
        # 转置让 head 维挨着 batch，每个头各自在 (T, head_dim) 上做注意力，分数不共享。
        # 阶段 C 的分组查询注意力会让 K/V 的头数少于 Q。现在还没做：每个头都有自己的 K 和 V。
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        # Step 4. Rotary position, if this config asked for it.
        # Positions are absolute: the first token of this call is pos0, not 0,
        # once a cache is already holding earlier tokens. Learned absolute
        # positions skip this and were added to the residual stream in GPT.forward.
        # 第 4 步. 如果配置选了 RoPE，就在这里旋转。
        # 位置是绝对的：缓存里已经有更早的 token 时，这次的第一个 token 是 pos0，不是 0。
        # 学习到的绝对位置不走这里，它在 GPT.forward 里加到残差流上。
        if self.use_rope:
            positions = torch.arange(pos0, pos0 + t, device=x.device)
            cos, sin = rope_cos_sin(positions, self.head_dim, self.rope_theta, x.dtype)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        # Step 5. Append this step's K and V to the cache, then attend against
        # the whole memory. K in the cache is already rotated, so we must not
        # rotate it again on the next token. Training passes cache=None and
        # attends only inside this window.
        # 第 5 步. 把这一步的 K、V 追加进缓存，再对整段记忆做注意力。
        # 缓存里的 K 已经旋转过，下一个 token 不能再转一次。
        # 训练时 cache=None，只在当前窗口内部做注意力。
        if cache is not None:
            cache.write(layer_idx, k, v, self.block_size)
            k = cache.keys[layer_idx]
            v = cache.values[layer_idx]

        # Step 6. Scores, causal mask, softmax, mix of values. See _attend.
        # Dropout of the attention weights is on only while training.
        # 第 6 步. 分数、因果掩码、softmax、对 V 的加权和。细节在 _attend。
        # 注意力权重的 dropout 只在训练时打开。
        y = _attend(q, k, v, dropout=self.dropout if self.training else 0.0)

        # Step 7. Put the heads back side by side.
        # (B, n_head, T, head_dim) -> (B, T, n_head, head_dim) -> (B, T, C).
        # contiguous() because transpose only changed strides; view needs a
        # dense layout. c_proj is the mix across heads: after this, a channel
        # can depend on every head, not only its own slice.
        # 第 7 步. 把各个头重新并排放好。
        # (B, n_head, T, head_dim) -> (B, T, n_head, head_dim) -> (B, T, C)。
        # transpose 只改了步长，view 要求内存连续，所以要 contiguous()。
        # c_proj 负责跨头混合：这一步之后，一个通道可以依赖所有头，而不只是自己那一段。
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        y = self.c_proj(y)

        # Step 8. Dropout on the residual branch, then the caller adds this
        # onto the skip connection. See Block.forward.
        # 第 8 步. 在残差支路上做 dropout。调用者再把它加回旁路。见 Block.forward。
        return self.resid_drop(y)


def _attend(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout: float
) -> torch.Tensor:
    """Causal attention. ``q`` is ``(B, H, Tq, D)``, ``k`` and ``v`` may be longer.

    Three cases, all the same mask:
      * square scores (training, or a prefill): ``is_causal=True``
      * one new query against a cache: it may see every stored key
      * a chunk of new queries against a cache: query i may see keys up
        through the matching new position, and no further

    Forbidden scores are set to -inf before the softmax. nanoGPT builds the
    same mask with a triangular buffer.

    中文: 因果注意力。``q`` 是 ``(B, H, Tq, D)``，``k`` 和 ``v`` 可以更长。

    三种情况是同一张掩码:
      * 方阵（训练或整段预填充）: 严格上三角不可见
      * 一个新 query 对一整段缓存: 可以看见所有已存的 key
      * 一段新 query 对缓存: 第 i 个 query 只能看到到它自己为止的 key

    被禁止的分数在 softmax 之前写成 -inf。nanoGPT 用下三角 buffer 做同一件事。
    """
    # Step 1. Attention scores = Q K^T / sqrt(head_dim).
    # q is (B, H, Tq, D), k is (B, H, Tk, D), so k.transpose(-2, -1) is (B, H, D, Tk)
    # and the matmul is (B, H, Tq, Tk): one score per query/key pair, per head.
    # Dividing by sqrt(D) keeps the dot product from growing with head_dim.
    # Without it, softmax saturates (one key gets probability ~1) and gradients vanish.
    # This scale is from "Attention Is All You Need".
    # 第 1 步. 注意力分数 = Q K^T / sqrt(head_dim)。
    # q 是 (B, H, Tq, D)，k 是 (B, H, Tk, D)，转置后乘出来是 (B, H, Tq, Tk)：
    # 每个头、每一对 query/key 一个分数。
    # 除以 sqrt(D) 是为了不让点积随着 head_dim 变大。否则 softmax 会饱和
    #（一个 key 的概率接近 1），梯度就消失了。这个缩放来自 Attention Is All You Need。
    head_dim = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))

    # Step 2. Causal mask. A token may read itself and every earlier key, never a future key.
    # Forbidden scores become -inf. After softmax those weights are exactly 0,
    # so the future token's V cannot leak into this position.
    #   * Training / prefill: Tq == Tk, the forbidden region is the strict upper triangle.
    #   * Decode of one new token: Tq == 1, that query is the newest token and may
    #     see the whole cache, including itself at the end. No mask.
    #   * A chunk appended to a cache: query i may see keys up through (past + i).
    # 第 2 步. 因果掩码。一个 token 可以读自己和更早的 key，不能读未来的 key。
    # 被禁止的分数改成 -inf，softmax 之后权重精确为 0，未来 token 的 V 就漏不进来。
    #   * 训练或整段预填充：Tq == Tk，禁止区是严格的上三角。
    #   * 解码一个新 token：Tq == 1，这个 query 就是最新的 token，可以看见整段缓存，
    #     包括末尾的它自己。不需要掩码。
    #   * 往缓存上追加一段：第 i 个 query 只能看到下标不超过 (past + i) 的 key。
    t_q = q.size(2)
    t_k = k.size(2)
    if t_q == t_k:
        future = torch.triu(torch.ones(t_q, t_k, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
    elif t_q != 1:
        past = t_k - t_q
        q_pos = torch.arange(t_q, device=q.device)[:, None]
        k_pos = torch.arange(t_k, device=q.device)[None, :]
        future = k_pos > (past + q_pos)
        scores = scores.masked_fill(future, float("-inf"))

    # Step 3. Softmax over keys (the last axis). Each query's weights now sum to 1.
    # A row is "how much of each past token should I copy".
    # 第 3 步. 在 key 那一维（最后一维）上做 softmax。每个 query 的权重和为 1。
    # 一行的意思是“过去每个 token 我该抄多少”。
    weights = torch.softmax(scores, dim=-1)

    # Step 4. Dropout on the weights, training only. This is nanoGPT's attn_dropout.
    # It is not applied at inference, so sampling is deterministic given the RNG of the sampler.
    # 第 4 步. 只在训练时对权重做 dropout，也就是 nanoGPT 的 attn_dropout。
    # 推理时不做，所以采样是否随机只取决于采样器自己的随机数。
    if dropout > 0:
        weights = F.dropout(weights, p=dropout)

    # Step 5. Mix values. weights is (B, H, Tq, Tk), v is (B, H, Tk, D),
    # product is (B, H, Tq, D): each new token is a weighted sum of value vectors.
    # 第 5 步. 混合 V。weights 是 (B, H, Tq, Tk)，v 是 (B, H, Tk, D)，
    # 乘积是 (B, H, Tq, D)：每个新 token 都是若干 value 向量的加权和。
    return weights @ v


class MLP(nn.Module):
    """Position-wise feed-forward network. The output shape matches the input.

    ``ffn: gelu`` is the GPT-2 / nanoGPT MLP: expand to ``4 * n_embd``, exact
    GELU, project back. ``ffn: swiglu`` is the gated form used by Qwen, LLaMA,
    and DeepSeek. Its hidden width is narrower so three matrices cost the same
    as the two GELU matrices. Stage B does not edit this class. An expert is
    one instance of it. The block only requires ``forward(x) -> same shape``.

    中文: 逐位置的前馈网络。输出形状和输入相同。

    ``ffn: gelu`` 是 GPT-2 / nanoGPT 的 MLP：扩到 ``4 * n_embd``，精确 GELU，再投回。
    ``ffn: swiglu`` 是 Qwen、LLaMA、DeepSeek 用的门控形式。隐层更窄，好让三张矩阵
    和两张 GELU 矩阵的参数量相同。阶段 B 不改这个类。一个专家就是它的一份实例。
    Block 只要求 ``forward(x)`` 返回同样的形状。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = config.ffn_hidden()
        self.ffn = config.ffn
        # c_fc is the up projection in both recipes. SwiGLU also has a gate of
        # the same shape. c_proj writes the residual branch in both recipes, so
        # the smaller residual init still finds it by name.
        # 两种配方里 c_fc 都是向上的投影。SwiGLU 另有一个同样形状的门。
        # 两种配方都用 c_proj 写回残差支路，所以按名字缩小的残差初始化仍能找到它。
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.c_gate = (
            nn.Linear(config.n_embd, hidden, bias=config.bias) if config.ffn == "swiglu" else None
        )
        if config.ffn == "gelu":
            # Exact GELU (erf), which is what nn.GELU() and nanoGPT use.
            # GPT-2's original TensorFlow code used the tanh approximation.
            # 精确 GELU（erf），即 nn.GELU() 和 nanoGPT 用的那种。
            # GPT-2 最初的 TensorFlow 代码用的是 tanh 近似。
            self.act = nn.GELU()
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1. Up projection, independently at every position.
        # (B, T, C) -> (B, T, H). Attention already mixed tokens. This function
        # does not: token t cannot see token t-1. That split of labor (mix
        # across time, then mix across channels) is the whole Transformer block.
        # 第 1 步. 向上投影，每个位置各自做。
        # (B, T, C) -> (B, T, H)。注意力已经在 token 之间混合过了。这个函数不再混合时间：
        # token t 看不到 t-1。先跨时间混合，再跨通道混合，这就是一个 Transformer 块的分工。
        up = self.c_fc(x)

        # Step 2. Nonlinearity. GELU is one smooth map. SwiGLU multiplies that
        # up-projection by SiLU of a second projection, the gate. SiLU(g) = g * sigmoid(g).
        # A closed gate zeros that channel. H is 4C for GELU and about 8C/3 for SwiGLU.
        # 第 2 步. 非线性。GELU 是一次光滑映射。SwiGLU 把向上的投影乘以另一个投影的 SiLU，
        # 那个投影是门。SiLU(g) = g * sigmoid(g)。门关上时，那个通道变成 0。
        # GELU 的 H 是 4C，SwiGLU 的 H 大约是 8C/3。
        if self.c_gate is None:
            hidden = self.act(up)
        else:
            gate = self.c_gate(x)
            hidden = F.silu(gate) * up

        # Step 3. Project H back to C so the residual add in Block.forward is legal.
        # 第 3 步. 把 H 投回 C，Block.forward 里的残差相加才合法。
        hidden = self.c_proj(hidden)

        # Step 4. Dropout on this branch only. The skip connection in the block
        # is not dropped, so the previous representation always has a path through.
        # Stage B builds several of these modules and runs one of them per token.
        # See envoy/model/moe.py.
        # 第 4 步. 只在这条支路上 dropout。块里的旁路不 dropout，所以上一层的表示总有一条路走通。
        # 阶段 B 造出好几份这个模块，每个 token 只跑其中一份。见 envoy/model/moe.py。
        return self.drop(hidden)


class Block(nn.Module):
    """Pre-norm residual block: attention, then MLP.

    ``x = x + sublayer(norm(x))`` is the residual stream. The skip path is the
    identity, so a layer can start as a no-op and depth does not have to
    re-learn the previous representation. Pre-norm (normalize before the
    sublayer, not after) is what GPT-2, nanoGPT, and DeepSeek all train.

    中文: Pre-norm 残差块：先注意力，再 MLP。

    ``x = x + sublayer(norm(x))`` 就是残差流。旁路是恒等映射，所以一层一开始
    可以接近什么都不做，更深的层不必把前面的表示重新学一遍。
    Pre-norm（子层之前归一化，而不是之后）是 GPT-2、nanoGPT 和 DeepSeek 都在训练的形式。
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.ln_1 = build_norm(config.norm, config.n_embd, config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = build_norm(config.norm, config.n_embd, config.bias)
        # A dense model, and the first n_dense_layers of an MoE model, use one MLP.
        # Later MoE layers use the router. Attention above is the same either way.
        # 稠密模型，以及 MoE 模型的前 n_dense_layers 层，用一个 MLP。
        # 后面的 MoE 层用路由器。上面的注意力在两种情况下一样。
        routed = config.mlp == "moe" and layer_idx >= config.n_dense_layers
        if routed:
            from envoy.model.moe import SparseMoE

            self.mlp = SparseMoE(config)
        else:
            self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
        pos0: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # Step 1. Attention residual.
        # ln_1(x) is a normalized *view* of the stream. The raw x on the left
        # of the add is the skip: if attention outputs 0, this layer changes nothing.
        # Pre-norm means the norm is inside the branch, not after the add.
        # 第 1 步. 注意力残差。
        # ln_1(x) 是残差流的一个归一化视图。加号左边的原始 x 是旁路：
        # 注意力如果输出 0，这一层就什么都不改。
        # Pre-norm 的意思是：归一化在支路里面，不在相加之后。
        attn_out = self.attn(self.ln_1(x), cache=cache, layer_idx=layer_idx, pos0=pos0)
        x = x + attn_out

        # Step 2. Feed-forward residual. A dense MLP returns a tensor.
        # A Switch MoE returns that tensor plus a balance loss and expert counts.
        # The skip around it does not change: a dropped or idle expert still
        # leaves the previous x in place.
        # 第 2 步. 前馈残差。稠密 MLP 返回一个张量。
        # Switch MoE 在那个张量之外再交回均衡损失和专家计数。
        # 旁边的旁路不变：专家被丢掉或者闲着，之前的 x 还在。
        raw = self.mlp(self.ln_2(x))
        balance = None
        expert_counts = None
        if hasattr(raw, "hidden"):
            balance = raw.balance
            expert_counts = raw.expert_counts
            raw = raw.hidden
        x = x + raw
        return x, balance, expert_counts


# Kept so a reader can find the residual-init constant next to the math.
# 放在这里，是为了让读者在公式旁边找到残差初始化用的常数。
RESIDUAL_INIT_SCALE = 0.02


def residual_proj_std(n_layer: int) -> float:
    """Std of the residual output projections, ``0.02 / sqrt(2 * n_layer)``.

    Each block adds two residual branches (attention and MLP). At init those
    branches are random, so the stream's variance would grow like the number
    of branches. Dividing by ``sqrt(2 * n_layer)`` keeps it flat. This is the
    GPT-2 rule, applied in nanoGPT to every weight named ``c_proj``.

    中文: 残差输出投影的标准差，``0.02 / sqrt(2 * n_layer)``。

    每个块有两条残差支路（注意力和 MLP）。初始化时它们是随机的，
    残差流的方差会跟着支路数量涨。除掉 ``sqrt(2 * n_layer)`` 把它拉平。
    这是 GPT-2 的规则，nanoGPT 用它初始化所有名叫 ``c_proj`` 的权重。
    """
    return RESIDUAL_INIT_SCALE / math.sqrt(2 * n_layer)
