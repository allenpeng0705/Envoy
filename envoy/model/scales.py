"""Teaching shape, or the depth and width published for DeepSeek-V4 and Kimi K3.

The YAML files stay at the teaching size. ``scale`` replaces ``n_layer`` and
``n_embd`` with a paper's numbers and keeps this block's head width (64).
The papers' compressed attention, fine-grained experts, and million-token
context stay on the preset as a record. This block does not build them.

中文: 教学尺寸，或者 DeepSeek-V4 和 Kimi K3 公布的深度与宽度。

YAML 保持教学尺寸。``scale`` 只把 ``n_layer`` 和 ``n_embd`` 换成论文里的数，
头宽仍是这个块的 64。论文里的压缩注意力、细粒度专家和百万上下文记在预设上，
这个块不会去建它们。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from envoy.model.config import ModelConfig

# Teaching configs use n_embd 384 and n_head 6, so each head is 64 wide.
# Production scales keep that head width. The papers' head counts belong to
# MLA / CSA / KDA, which do not split the residual width the way this attention does.
# 教学配置是宽 384、6 个头，所以每个头宽 64。
# 生产规模沿用这个头宽。论文里的头数属于 MLA / CSA / KDA，
# 不是把残差宽度切成这么多份。
HEAD_DIM = 64


@dataclass(frozen=True)
class Scale:
    name: str
    kind: str
    citation: str
    n_layer: int | None = None
    n_embd: int | None = None
    paper_total: int | None = None
    paper_active: int | None = None
    paper_heads: int | None = None
    paper_routed_experts: int | None = None
    paper_active_experts: int | None = None
    paper_shared_experts: int | None = None
    paper_expert_intermediate: int | None = None
    paper_context: int | None = None


SCALES: dict[str, Scale] = {
    "teaching": Scale(
        name="teaching",
        kind="teaching",
        citation="the shape written in the YAML",
    ),
    # DeepSeek-V4 technical report, arXiv:2606.19348, section 4.2.1.
    # Totals are the paper's reported round numbers.
    "v4-flash": Scale(
        name="v4-flash",
        kind="production",
        citation="DeepSeek-V4-Flash, arXiv:2606.19348",
        n_layer=43,
        n_embd=4096,
        paper_total=284_000_000_000,
        paper_active=13_000_000_000,
        paper_heads=64,
        paper_routed_experts=256,
        paper_active_experts=6,
        paper_shared_experts=1,
        paper_expert_intermediate=2048,
        paper_context=1_000_000,
    ),
    "v4-pro": Scale(
        name="v4-pro",
        kind="production",
        citation="DeepSeek-V4-Pro, arXiv:2606.19348",
        n_layer=61,
        n_embd=7168,
        paper_total=1_600_000_000_000,
        paper_active=49_000_000_000,
        paper_heads=128,
        paper_routed_experts=384,
        paper_active_experts=6,
        paper_shared_experts=1,
        paper_expert_intermediate=3072,
        paper_context=1_000_000,
    ),
    # Kimi K3 technical report, arXiv:2607.24653, Table 1.
    "k3": Scale(
        name="k3",
        kind="production",
        citation="Kimi K3, arXiv:2607.24653",
        n_layer=93,
        n_embd=7168,
        paper_total=2_780_000_000_000,
        paper_active=104_200_000_000,
        paper_heads=96,
        paper_routed_experts=896,
        paper_active_experts=16,
        paper_shared_experts=2,
        paper_expert_intermediate=3072,
        paper_context=1_048_576,
    ),
}


def get_scale(name: str) -> Scale:
    try:
        return SCALES[name]
    except KeyError as exc:
        known = ", ".join(SCALES)
        raise ValueError(f"scale must be one of: {known}") from exc


def apply_scale(model: ModelConfig, name: str) -> ModelConfig:
    """Return ``model`` with a production depth and width, or the same object.

    中文: 返回换成生产深度和宽度之后的 ``model``。教学规模则原样返回。
    """
    spec = get_scale(name)
    if spec.kind == "teaching":
        return model
    if spec.n_embd is None or spec.n_layer is None:
        raise ValueError(f"scale {name} has no depth and width")
    if spec.n_embd % HEAD_DIM != 0:
        raise ValueError(f"scale {name} hidden size {spec.n_embd} is not divisible by head width {HEAD_DIM}")
    scaled = replace(
        model,
        n_layer=spec.n_layer,
        n_embd=spec.n_embd,
        n_head=spec.n_embd // HEAD_DIM,
    )
    scaled.validate(require_vocab=scaled.vocab_size > 0)
    return scaled
