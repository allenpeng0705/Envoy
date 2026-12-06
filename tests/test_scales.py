"""The teaching YAML stays put. Production scales only change depth and width."""

from __future__ import annotations

from pathlib import Path

import pytest

from envoy.config import ConfigError, load_run_config
from envoy.model.config import ModelConfig
from envoy.model.count import parameter_counts
from envoy.model.gpt import GPT

ROOT = Path(__file__).resolve().parents[1]


def test_teaching_yaml_is_unchanged_by_the_default_scale():
    cfg = load_run_config(ROOT / "configs" / "a_gpt.yaml")
    assert cfg.scale == "teaching"
    assert cfg.model.n_layer == 6
    assert cfg.model.n_embd == 384
    assert cfg.model.n_head == 6
    assert cfg.out_dir == "runs/a_gpt"


def test_production_scales_copy_depth_and_width_and_keep_the_head_width():
    flash = load_run_config(ROOT / "configs" / "a_gpt.yaml", scale="v4-flash")
    pro = load_run_config(ROOT / "configs" / "b_moe.yaml", scale="v4-pro")
    k3 = load_run_config(ROOT / "configs" / "a_gpt.yaml", scale="k3")
    assert (flash.model.n_layer, flash.model.n_embd, flash.model.n_head) == (43, 4096, 64)
    assert (pro.model.n_layer, pro.model.n_embd, pro.model.n_head) == (61, 7168, 112)
    assert (k3.model.n_layer, k3.model.n_embd, k3.model.n_head) == (93, 7168, 112)
    assert flash.model.head_dim == pro.model.head_dim == k3.model.head_dim == 64
    assert pro.model.mlp == "moe" and pro.model.n_experts == 4 and pro.model.moe_top_k == 1
    assert pro.model.block_size == 256
    assert pro.out_dir == "runs/b_moe_v4-pro"


def test_unknown_scale_is_rejected():
    with pytest.raises(ConfigError, match="scale must be one of"):
        load_run_config(ROOT / "configs" / "a_gpt.yaml", scale="v3")


def test_parameter_arithmetic_matches_a_constructed_module():
    dense = ModelConfig(
        vocab_size=32,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        bias=False,
        norm="rmsnorm",
        pos_encoding="rope",
        tie_embeddings=True,
    )
    moe = ModelConfig(
        vocab_size=32,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_embd=32,
        mlp="moe",
        n_experts=4,
        moe_top_k=1,
    )
    nano = ModelConfig(
        vocab_size=20,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_embd=32,
        bias=True,
        norm="layernorm",
        pos_encoding="learned",
        tie_embeddings=False,
    )
    for config in (dense, moe, nano):
        model = GPT(config)
        counted = parameter_counts(config)
        assert counted["parameters"] == model.num_params()
        assert counted["active_parameters"] == model.active_params()
        assert counted["flops_n"] == model.flops_n()
