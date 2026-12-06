"""Stage B: the router, the balance loss, and active parameters versus the dense MLP."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from envoy.config import RunConfig, TrainConfig, load_run_config
from envoy.eval.profile import flop_report
from envoy.model.blocks import MLP
from envoy.model.cache import KVCache
from envoy.model.config import ModelConfig
from envoy.model.count import parameter_counts
from envoy.model.gpt import GPT
from envoy.model.moe import SparseMoE
from envoy.train.loop import train
from envoy.train.losses import token_cross_entropy

ROOT = Path(__file__).resolve().parents[1]


def _cfg(**overrides) -> ModelConfig:
    raw = dict(
        vocab_size=32,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        bias=False,
        norm="rmsnorm",
        pos_encoding="rope",
        mlp="moe",
        n_experts=4,
        moe_top_k=1,
        moe_aux_weight=0.01,
        capacity_factor=0.0,
        router_jitter=0.0,
    )
    raw.update(overrides)
    return ModelConfig(**raw)


def test_stored_params_rise_and_active_params_stay_near_dense():
    dense = GPT(_cfg(mlp="dense"))
    moe = GPT(_cfg())
    gates = _cfg().n_layer * _cfg().n_embd * _cfg().n_experts
    assert moe.num_params() > dense.num_params()
    assert moe.active_params() == dense.num_params() + gates
    assert moe.active_params() < moe.num_params()
    dense_flops = flop_report(dense, block_size=16)["train_flops_per_token"]
    moe_flops = flop_report(moe, block_size=16)["train_flops_per_token"]
    assert moe_flops < dense_flops * 1.05
    assert flop_report(moe, block_size=16)["stage"] == "B"


def test_balance_is_one_when_dispatch_and_probability_are_uniform():
    # Token i is a one-hot vector on channel i, and expert i reads that channel.
    # Each token is sent to a different expert. f and P are both uniform,
    # so E * sum(f * P) = 1.
    moe = SparseMoE(_cfg(n_layer=1)).eval()
    x = torch.zeros(1, 4, 32)
    with torch.no_grad():
        moe.gate.weight.zero_()
        for expert in range(4):
            moe.gate.weight[expert, expert] = 5.0
            x[0, expert, expert] = 1.0
    out = moe(x)
    assert torch.allclose(out.balance, torch.tensor(1.0), atol=1e-4)
    assert torch.allclose(out.expert_counts, torch.ones(4))


def test_balance_rises_when_one_expert_takes_every_token():
    moe = SparseMoE(_cfg(n_layer=1, n_experts=4)).eval()
    x = torch.ones(1, 8, 32)
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[0].fill_(5.0)
    out = moe(x)
    # Collapsed dispatch: the loss approaches n_experts, here 4.
    assert out.balance.item() > 3.5
    assert out.expert_counts[0].item() == 8
    assert out.expert_counts[1:].sum().item() == 0


def test_router_gets_a_gradient_from_the_balance_term():
    moe = SparseMoE(_cfg(n_layer=1)).train()
    x = torch.ones(2, 4, 32)
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[0].fill_(2.0)
    out = moe(x)
    out.balance.backward()
    assert moe.gate.weight.grad is not None
    assert moe.gate.weight.grad.abs().sum().item() > 0


def test_capacity_runs_only_the_highest_scoring_tokens():
    moe = SparseMoE(_cfg(n_layer=1, n_experts=2, capacity_factor=0.5)).eval()
    # N=4, experts=2, factor=0.5 -> capacity ceil(0.5 * 4 / 2) = 1.
    x = torch.ones(1, 4, 32)
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[0].fill_(5.0)
    calls = []
    inner = moe.experts[0].forward

    def spy(hidden):
        calls.append(hidden.shape[0])
        return inner(hidden)

    moe.experts[0].forward = spy
    out = moe(x)
    assert calls == [1]
    # The router still assigned all four tokens. Capacity only skipped the run.
    assert out.expert_counts[0].item() == 4
    nonzero = out.hidden.detach().abs().sum(dim=-1) > 0
    assert int(nonzero.sum()) == 1


def test_top2_assigns_two_experts_per_token():
    moe = SparseMoE(_cfg(n_layer=1, moe_top_k=2)).eval()
    x = torch.randn(2, 5, 32)
    out = moe(x)
    assert out.expert_counts.sum().item() == 2 * 5 * 2
    assert out.hidden.shape == x.shape


def test_moe_keeps_the_causal_mask_and_the_kv_cache():
    torch.manual_seed(0)
    model = GPT(_cfg()).eval()
    idx = torch.randint(0, 32, (2, 12))
    base = model(idx).logits
    changed = idx.clone()
    changed[:, 10:] = torch.randint(0, 32, (2, 2))
    other = model(changed).logits
    assert torch.allclose(base[:, :10], other[:, :10])

    full = base
    cache = KVCache.empty(model.config.n_layer)
    first = model(idx[:, :7], cache=cache).logits
    second = model(idx[:, 7:], cache=cache).logits
    assert torch.allclose(full[:, :7], first, atol=1e-5, rtol=1e-5)
    assert torch.allclose(full[:, 7:], second, atol=1e-5, rtol=1e-5)


def test_moe_overfit_loss_falls():
    torch.manual_seed(0)
    text_ids = torch.arange(16).repeat(8)
    model = GPT(
        _cfg(vocab_size=16, block_size=16, n_layer=2, n_head=2, n_embd=32, n_experts=4)
    )
    x = text_ids[:16].unsqueeze(0)
    y = torch.roll(text_ids[:16], shifts=-1).unsqueeze(0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    with torch.no_grad():
        first = token_cross_entropy(model(x).logits, y).item()
    for _ in range(50):
        loss = token_cross_entropy(model(x).logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        last = token_cross_entropy(model(x).logits, y).item()
    assert last < first - 0.5


def test_b_moe_config_matches_the_dense_baseline_width():
    base = load_run_config(ROOT / "configs" / "a_gpt.yaml")
    moe = load_run_config(ROOT / "configs" / "b_moe.yaml")
    assert base.model.n_layer == moe.model.n_layer == 6
    assert base.model.n_embd == moe.model.n_embd == 384
    assert base.model.mlp == "dense"
    assert moe.model.mlp == "moe"
    assert moe.model.n_experts == 4
    assert moe.model.moe_top_k == 1
    assert moe.model.n_shared_experts == 0
    assert moe.model.n_dense_layers == 0
    assert moe.model.router == "switch"
    assert moe.model.ffn_hidden_size == 0
    flex = load_run_config(ROOT / "configs" / "b_moe_flex.yaml")
    assert flex.model.ffn == "swiglu"
    assert flex.model.ffn_hidden() == 256
    assert flex.model.n_experts == 8
    assert flex.model.n_shared_experts == 1
    assert flex.model.n_dense_layers == 1
    assert flex.model.moe_top_k == 2


def test_shared_expert_remains_when_routed_experts_are_zero():
    moe = SparseMoE(_cfg(n_layer=1, n_shared_experts=1)).eval()
    x = torch.randn(1, 4, 32)
    full = moe(x).hidden
    with torch.no_grad():
        moe.shared[0].c_proj.weight.zero_()
    routed_only = moe(x).hidden
    assert not torch.allclose(full, routed_only)


def test_top2_capacity_counts_every_slot():
    moe = SparseMoE(_cfg(n_layer=1, n_experts=2, moe_top_k=2, capacity_factor=0.5)).eval()
    # N=4, K=2, E=2, factor=0.5 -> capacity ceil(0.5 * 4 * 2 / 2) = 2.
    x = torch.randn(1, 4, 32)
    calls = []
    inner = moe.experts[0].forward

    def spy(hidden):
        calls.append(hidden.shape[0])
        return inner(hidden)

    moe.experts[0].forward = spy
    moe(x)
    assert calls == [2]


def test_first_layers_can_stay_dense_and_the_width_is_configurable():
    cfg = _cfg(
        n_layer=2,
        n_dense_layers=1,
        n_shared_experts=1,
        ffn="swiglu",
        ffn_hidden_size=16,
        n_experts=4,
        moe_top_k=2,
    )
    model = GPT(cfg)
    assert isinstance(model.blocks[0].mlp, MLP)
    assert isinstance(model.blocks[1].mlp, SparseMoE)
    assert model.blocks[1].mlp.shared[0].c_fc.out_features == 16
    assert model.num_params() == parameter_counts(cfg)["parameters"]
    assert model.active_params() == parameter_counts(cfg)["active_parameters"]


def test_two_train_steps_log_an_expert_histogram(tmp_path: Path):
    text = tmp_path / "tiny.txt"
    text.write_text("to be or not to be that is the question " * 40, encoding="utf-8")
    cfg = RunConfig(
        run_name="moe-smoke",
        seed=1,
        device="cpu",
        dtype="float32",
        model=_cfg(vocab_size=0, block_size=16, n_layer=2, n_head=2, n_embd=32),
        data_path=str(text),
        train_frac=0.9,
        train=TrainConfig(
            batch_size=4,
            grad_accum=1,
            max_steps=2,
            eval_interval=1,
            eval_batches=2,
            log_interval=1,
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=1,
            weight_decay=0.0,
            betas=(0.9, 0.95),
            grad_clip=1.0,
        ),
        temperature=1.0,
        top_k=0,
        max_new_tokens=4,
        out_dir=str(tmp_path / "run"),
    )
    train(cfg)
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    scored = [row for row in rows if "expert_fraction" in row]
    assert scored
    fraction = scored[-1]["expert_fraction"]
    assert len(fraction) == 4
    assert abs(sum(fraction) - 1.0) < 1e-4
