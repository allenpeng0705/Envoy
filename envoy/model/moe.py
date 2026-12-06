"""Switch-style mixture of experts. This replaces the dense MLP and nothing else.

One token still does about one MLP's worth of math. The other experts are
stored weights that this token does not touch. That is the whole stage-B claim:
the parameter count goes up, the FLOPs per token stay near the dense MLP.

Reference: "Switch Transformers" (Fedus, Zoph, Shazeer, 2021), top-1 routing
plus the load-balancing auxiliary loss. Top-2 is the same router with k=2,
which is what GShard used. Attention is not modified here.

中文: Switch 风格的混合专家。它只替换稠密 MLP，别的不动。

一个 token 仍然只做大约一个 MLP 的计算。其他专家是存着的权重，这个 token 碰不到。
这就是阶段 B 要看的事：参数变多，每个 token 的 FLOPs 仍接近那个稠密 MLP。

参照 Switch Transformers（Fedus, Zoph, Shazeer, 2021）：top-1 路由，
加上负载均衡附加损失。top-2 是同一个路由器取 k=2，GShard 用的就是这个。
这里不改注意力。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from envoy.model.config import ModelConfig


@dataclass
class MoEOutput:
    """Expert mixture, the balance term, and how many tokens each expert was assigned.

    ``expert_counts`` is the router's decision, before any capacity drop.
    A dropped token was still assigned; it just did not run.

    中文: 专家混合的结果、均衡项，以及每个专家被分到的 token 数。

    ``expert_counts`` 是路由器的决定，发生在容量丢弃之前。
    被丢掉的 token 仍然算被分配了，只是没有真正跑专家。
    """

    hidden: torch.Tensor
    balance: torch.Tensor
    expert_counts: torch.Tensor


class SwitchRouter(nn.Module):
    """Top-k softmax router. ``config.router`` names this class.

    A later router replaces this module and returns the same four tensors:
    the chosen probabilities, the expert ids, the balance term, and the
    assignment counts. The dispatcher in ``SparseMoE`` does not care how
    those four were computed.

    中文: top-k softmax 路由器。``config.router`` 指向这个类。

    以后的路由器替换这个模块，并交回同样的四个张量：选中的概率、专家编号、
    均衡项、分配计数。``SparseMoE`` 里的分发不关心这四个数是怎么算出来的。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_experts = config.n_experts
        self.top_k = config.moe_top_k
        self.router_jitter = config.router_jitter
        # Gate maps C -> E. No bias: a zero weight then means a uniform router.
        # The training init is small and random, not exactly zero, so top-k
        # does not dump every tied token onto expert 0.
        # 门把 C 映到 E。没有 bias：权重如果全是 0，路由就是均匀的。
        # 训练时的初始化是小的随机数，不是精确的 0，避免分数打平时 top-k
        # 把所有 token 都倒给 0 号专家。
        self.gate = nn.Linear(config.n_embd, config.n_experts, bias=False)

    def forward(self, flat: torch.Tensor):
        """Route ``(N, C)`` tokens. Returns ``top_val, top_idx, balance, assigned``.

        中文: 给 ``(N, C)`` 的 token 路由。返回 ``top_val, top_idx, balance, assigned``。
        """
        # Step 1. Router logits. Switch multiplies the input by uniform jitter
        # during training so two experts with almost the same score trade places
        # instead of one expert winning forever on a tie.
        # (N, C) @ (C, E) -> (N, E). One score per expert, per token.
        # 第 1 步. 路由器的 logits。Switch 在训练时给输入乘上均匀抖动，
        # 这样分数几乎一样的两个专家会互换，而不是打平的时候永远同一个专家赢。
        # (N, C) @ (C, E) -> (N, E)。每个 token、每个专家一个分数。
        gate_in = flat
        if self.training and self.router_jitter > 0:
            low = 1.0 - self.router_jitter
            high = 1.0 + self.router_jitter
            gate_in = flat * torch.empty_like(flat).uniform_(low, high)
        logits = self.gate(gate_in)

        # Step 2. Softmax over experts. Row sums to 1. This is P, the probability
        # the load-balance loss can differentiate. The hard top-k choice below
        # is not differentiable; P is how the router still gets a gradient.
        # 第 2 步. 在专家那一维上做 softmax。每一行和为 1。这就是 P，
        # 负载均衡损失可以对它求导。下面的 top-k 硬选择不可导；
        # 路由器还能收到梯度，靠的就是 P。
        probs = F.softmax(logits, dim=-1)

        # Step 3. Keep the k largest probabilities and their expert ids.
        # top_val, top_idx: (N, K). Switch uses K=1. K=2 is GShard-style.
        # 第 3 步. 留下最大的 k 个概率和对应的专家编号。
        # top_val、top_idx 的形状是 (N, K)。Switch 用 K=1。K=2 是 GShard 那种。
        top_val, top_idx = torch.topk(probs, k=self.top_k, dim=-1)

        # Step 4. Dispatch fraction f, with the gradient stopped.
        # f_i = (times expert i was chosen) / (N * K). It sums to 1.
        # detach: the auxiliary loss must not differentiate through the hard
        # assignment, or the router gets a noisy non-differentiable path.
        # The paper differentiates only through P.
        # 第 4 步. 分配比例 f，梯度在这里停住。
        # f_i = （专家 i 被选中的次数）/ (N * K)。它们的和是 1。
        # detach：附加损失不能从这条硬分配反传，否则路由器会走一条不可导的路。
        # 论文只通过 P 反传。
        assigned = torch.zeros(self.n_experts, device=flat.device, dtype=torch.float32)
        for slot in range(self.top_k):
            assigned = assigned + torch.bincount(top_idx[:, slot], minlength=self.n_experts).to(torch.float32)
        dispatch_fraction = (assigned / assigned.sum()).detach()

        # Step 5. Switch auxiliary loss: E * sum_i(f_i * P_i), where P_i is the
        # mean router probability of expert i over the tokens in this batch.
        # Balanced router: f_i = P_i = 1/E, and the product sum is 1/E, so the
        # loss equals 1. Collapsed router: one expert gets every token and
        # almost all the probability, and the loss rises toward E.
        # The trainer multiplies by moe_aux_weight (0.01 in the Switch paper).
        # 第 5 步. Switch 的附加损失：E * sum_i(f_i * P_i)。
        # P_i 是这个 batch 里专家 i 的平均路由概率。
        # 均衡时 f_i = P_i = 1/E，乘积的和是 1/E，损失等于 1。
        # 塌缩时一个专家拿走所有 token 和几乎全部概率，损失升向 E。
        # 训练器再乘 moe_aux_weight（Switch 论文里是 0.01）。
        mean_prob = probs.mean(dim=0)
        balance = self.n_experts * torch.sum(dispatch_fraction * mean_prob)
        return top_val, top_idx, balance, assigned


class SparseMoE(nn.Module):
    """Switch router, routed experts, and optional shared experts.

    A shared expert runs for every token and is added with weight 1. The
    routed experts still run only for the tokens the router picked. Dropped
    tokens keep the shared output, so a bad route does not zero the branch.

    中文: Switch 路由器、被路由的专家，以及可选的共享专家。

    共享专家对每个 token 都跑，权重为 1 地加进去。被路由的专家仍只跑路由器选中的 token。
    被丢掉的 token 仍留着共享专家的输出，所以一次糟糕的路由不会把这条支路变成 0。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        # Imported here so blocks.py can import this class without a cycle.
        # MLP is the dense channel-mix. An expert is that same function.
        # 放在这里导入，是为了让 blocks.py 能导入本类而不绕成环。
        # MLP 是稠密的通道混合。一个专家就是同一个函数。
        from envoy.model.blocks import MLP

        config.validate(require_vocab=False)
        if config.router != "switch":
            raise ValueError("router must be 'switch'")
        self.n_experts = config.n_experts
        self.top_k = config.moe_top_k
        self.capacity_factor = config.capacity_factor
        self.router = SwitchRouter(config)
        self.experts = nn.ModuleList(MLP(config) for _ in range(config.n_experts))
        self.shared = nn.ModuleList(MLP(config) for _ in range(config.n_shared_experts))

    @property
    def gate(self) -> nn.Linear:
        return self.router.gate

    def inactive_params(self) -> int:
        """Weights a single token does not multiply.

        Top-k experts run. The other copies are stored but idle for that token.
        The gate is small and always runs, so it is not included here.

        中文: 一个 token 不会去乘的那些权重。

        只有 top-k 个专家会跑。其余几份存着，但对这个 token 是闲的。
        门很小，而且每次都跑，所以不记在这里。
        """
        one = sum(p.numel() for p in self.experts[0].parameters())
        return (self.n_experts - self.top_k) * one

    def forward(self, x: torch.Tensor) -> MoEOutput:
        # Step 1. Flatten the batch and the time axes. The router and the experts
        # are position-wise: token t never reads token t-1 inside this module.
        # Attention already did the mixing across time. Shape (B, T, C) -> (N, C).
        # 第 1 步. 把 batch 和时间折到一起。路由器和专家都是逐位置的：
        # 在这个模块里，token t 读不到 token t-1。跨时间的混合已经在注意力里做完了。
        # 形状 (B, T, C) -> (N, C)。
        b, t, c = x.shape
        flat = x.reshape(-1, c)
        n_tokens = flat.size(0)

        # Step 2. Route. The Switch router owns the gate, the jitter, top-k, and
        # the balance term. A different router can replace that module later.
        # 第 2 步. 路由。Switch 路由器掌管门、抖动、top-k 和均衡项。
        # 以后可以换成另一个路由器模块。
        top_val, top_idx, balance, assigned = self.router(flat)

        # Step 3. Shared experts run on every token, with weight 1. Their output
        # is already in ``mixed`` before any routed expert is added, so a token
        # the router drops still leaves this layer with a feed-forward.
        # 第 3 步. 共享专家对每个 token 都跑，权重是 1。它们的输出在任何被路由的专家
        # 加上去之前就已经在 ``mixed`` 里，所以路由器丢掉的 token 离开这一层时仍有前馈。
        mixed = torch.zeros_like(flat)
        for expert in self.shared:
            mixed = mixed + expert(flat)

        # Step 4. Run only the chosen experts. A token's routed output is
        # sum_{chosen i} P(token, i) * expert_i(token). Multiplying by the
        # router probability is the Switch rule: an unsure token contributes
        # a smaller expert update. Capacity counts slots, N * K, so top-2 does
        # not give each expert the top-1 budget. A dropped token adds nothing
        # further; the shared output and the residual skip remain.
        # 第 4 步. 只跑被选中的专家。一个 token 的路由输出是
        # sum_{被选中的 i} P(token, i) * expert_i(token)。
        # 乘上路由概率是 Switch 的规则：拿不准的 token 对专家输出的贡献更小。
        # 容量按槽位 N * K 来算，所以 top-2 不会沿用 top-1 的名额。
        # 被丢掉的 token 不再加东西；共享输出和残差旁路还在。
        capacity = _capacity(n_tokens, self.n_experts, self.top_k, self.capacity_factor)
        for expert_id, expert in enumerate(self.experts):
            chosen = top_idx == expert_id
            if not bool(chosen.any()):
                # This expert is idle on this batch. It gets no gradient from
                # the tokens. The balance term above is what pushes the router
                # to send it some next time.
                # 这个专家在这个 batch 上是闲的，token 不会给它梯度。
                # 上面的均衡项负责推路由器下次分一点给它。
                continue
            token_ids, slots = chosen.nonzero(as_tuple=True)
            gate_prob = top_val[token_ids, slots]
            if capacity is not None and token_ids.numel() > capacity:
                keep = torch.topk(gate_prob, k=capacity, dim=0).indices
                token_ids = token_ids[keep]
                gate_prob = gate_prob[keep]
            expert_out = expert(flat.index_select(0, token_ids))
            mixed.index_add_(0, token_ids, expert_out * gate_prob.unsqueeze(-1))

        # Step 5. Restore (B, T, C) so the residual add in the block is legal.
        # 第 5 步. 变回 (B, T, C)，块里的残差相加才合法。
        hidden = mixed.view(b, t, c)
        return MoEOutput(hidden=hidden, balance=balance, expert_counts=assigned.detach())


def _capacity(n_tokens: int, n_experts: int, top_k: int, factor: float) -> int | None:
    """Max tokens one expert may run, or None when dropping is off.

    The budget is ``factor * (tokens * top_k) / experts``. Each token asks for
    ``top_k`` slots, so a top-2 router has twice the assignments of top-1.
    ``factor`` 0 means every assigned token runs.

    中文: 一个专家最多跑多少 token。关掉丢弃时返回 None。

    名额是 ``factor * (tokens * top_k) / experts``。每个 token 要 ``top_k`` 个槽，
    所以 top-2 的分配次数是 top-1 的两倍。``factor`` 为 0 表示分配到的 token 都跑。
    """
    if factor <= 0:
        return None
    slots = n_tokens * top_k
    return max(1, int(math.ceil(factor * slots / n_experts)))
