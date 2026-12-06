"""SwiGLU feed-forward. Same parameter count as GELU, gated hidden state."""

from pathlib import Path

import torch
import torch.nn.functional as F

from envoy.config import load_run_config
from envoy.model.blocks import MLP
from envoy.model.config import ModelConfig
from envoy.model.count import parameter_counts
from envoy.model.gpt import GPT

ROOT = Path(__file__).resolve().parents[1]


def test_swiglu_config_matches_the_gelu_baseline_count():
    base = load_run_config(ROOT / "configs" / "a_gpt.yaml")
    cfg = load_run_config(ROOT / "configs" / "a_gpt_swiglu.yaml")
    assert base.model.ffn == "gelu"
    assert cfg.model.ffn == "swiglu"
    assert cfg.model.n_layer == base.model.n_layer == 6
    assert cfg.model.n_embd == 384
    assert cfg.model.ffn_hidden() == 1024
    assert base.model.ffn_hidden() == 1536
    char = dict(vocab_size=65, block_size=256, n_layer=6, n_head=6, n_embd=384, tie_embeddings=True)
    gelu = parameter_counts(ModelConfig(ffn="gelu", **char))
    swiglu = parameter_counts(ModelConfig(ffn="swiglu", **char))
    assert gelu["parameters"] == swiglu["parameters"] == 10_646_784
    moe_gelu = parameter_counts(ModelConfig(mlp="moe", ffn="gelu", **char))
    moe_swiglu = parameter_counts(ModelConfig(mlp="moe", ffn="swiglu", **char))
    assert moe_gelu["parameters"] == moe_swiglu["parameters"]
    assert moe_gelu["active_parameters"] == moe_swiglu["active_parameters"]


def test_swiglu_forward_is_silu_of_the_gate_times_the_up_projection():
    config = ModelConfig(
        vocab_size=16, block_size=8, n_layer=1, n_head=4, n_embd=12, ffn="swiglu",
    )
    assert config.ffn_hidden() == 32
    layer = MLP(config)
    layer.eval()
    x = torch.randn(2, 5, 12)
    with torch.no_grad():
        up = layer.c_fc(x)
        gate = layer.c_gate(x)
        expected = layer.c_proj(F.silu(gate) * up)
        actual = layer(x)
    assert actual.shape == (2, 5, 12)
    assert torch.allclose(actual, expected)


def test_swiglu_model_trains_the_gate():
    config = ModelConfig(
        vocab_size=32, block_size=16, n_layer=1, n_head=4, n_embd=24,
        ffn="swiglu", tie_embeddings=True,
    )
    torch.manual_seed(0)
    model = GPT(config)
    gelu = ModelConfig(
        vocab_size=32, block_size=16, n_layer=1, n_head=4, n_embd=24,
        ffn="gelu", tie_embeddings=True,
    )
    assert model.num_params() == GPT(gelu).num_params()
    idx = torch.randint(0, 32, (2, 8))
    loss = torch.nn.functional.cross_entropy(model(idx).logits.flatten(0, 1), idx.flatten())
    loss.backward()
    gate = model.blocks[0].mlp.c_gate
    assert gate.weight.grad is not None
    assert gate.weight.grad.abs().sum() > 0
