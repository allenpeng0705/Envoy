"""Stage A checks: shapes, the causal mask, the KV cache, a tiny overfit, the product path."""

from __future__ import annotations

from pathlib import Path

import torch

from envoy.config import load_run_config
from envoy.eval.profile import flop_report
from envoy.infer.engine import generate
from envoy.model.cache import KVCache
from envoy.model.config import ModelConfig
from envoy.model.gpt import GPT
from envoy.train.losses import token_cross_entropy, total_loss
from envoy.train.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]


def _tiny(**overrides) -> GPT:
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
        tie_embeddings=True,
    )
    raw.update(overrides)
    model = GPT(ModelConfig(**raw))
    model.eval()
    return model


def test_parameter_count_is_hand_checked():
    # vocab 32 * n_embd 32, tied with the LM head.
    # Per layer, bias-free, RMSNorm: see notes/a_gpt.en.md for the addition.
    model = _tiny()
    assert model.lm_head.weight is model.tok_emb.weight
    assert model.num_params() == 25760
    assert model.active_params() == model.num_params()
    assert model.flops_n() == model.num_params()
    report = flop_report(model, block_size=16)
    attn_fwd = 4 * 2 * 4 * 8 * 16
    assert report["train_flops_per_token"] == 6 * 25760 + 3 * attn_fwd
    assert report["infer_flops_per_token"] == 2 * 25760 + attn_fwd


def test_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    model = _tiny()
    idx = torch.randint(0, 32, (2, 16))
    base = model(idx).logits
    changed = idx.clone()
    changed[:, 10:] = torch.randint(0, 32, (2, 6))
    other = model(changed).logits
    # Logit at t was computed from tokens 0..t only. Tokens 10..15 changed,
    # so positions 0..9 must be identical and the tail must move.
    assert torch.allclose(base[:, :10], other[:, :10])
    assert not torch.allclose(base[:, 10:], other[:, 10:])


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = _tiny()
    idx = torch.randint(0, 32, (2, 12))
    full = model(idx).logits
    cache = KVCache.empty(model.config.n_layer)
    first = model(idx[:, :7], cache=cache).logits
    second = model(idx[:, 7:], cache=cache).logits
    assert torch.allclose(full[:, :7], first, atol=1e-5, rtol=1e-5)
    assert torch.allclose(full[:, 7:], second, atol=1e-5, rtol=1e-5)

    cache = KVCache.empty(model.config.n_layer)
    pieces = []
    for t in range(idx.size(1)):
        pieces.append(model(idx[:, t : t + 1], cache=cache).logits)
    stepped = torch.cat(pieces, dim=1)
    assert torch.allclose(full, stepped, atol=1e-5, rtol=1e-5)


def test_learned_positions_match_nanoGPT_style_block():
    torch.manual_seed(0)
    model = _tiny(pos_encoding="learned", norm="layernorm", bias=True)
    idx = torch.randint(0, 32, (2, 10))
    full = model(idx).logits
    cache = KVCache.empty(model.config.n_layer)
    left = model(idx[:, :4], cache=cache).logits
    right = model(idx[:, 4:], cache=cache).logits
    assert torch.allclose(full[:, :4], left, atol=1e-5, rtol=1e-5)
    assert torch.allclose(full[:, 4:], right, atol=1e-5, rtol=1e-5)
    assert model.pos_emb.weight.shape == (32, 32)


def test_greedy_cache_matches_recompute():
    torch.manual_seed(0)
    model = _tiny()
    idx = torch.randint(0, 32, (1, 5))
    cached = generate(model, idx.clone(), max_new_tokens=4, greedy=True, use_cache=True)
    fresh = generate(model, idx.clone(), max_new_tokens=4, greedy=True, use_cache=False)
    assert torch.equal(cached, fresh)
    assert cached.shape == (1, 9)


def test_sequence_longer_than_block_is_rejected():
    model = _tiny(block_size=8)
    idx = torch.randint(0, 32, (1, 9))
    try:
        model(idx)
    except ValueError as exc:
        assert "block_size" in str(exc)
    else:
        raise AssertionError("expected block_size error")


def test_aux_loss_is_added_without_changing_cross_entropy():
    logits = torch.zeros(2, 4, 5)
    targets = torch.zeros(2, 4, dtype=torch.long)
    extra = torch.tensor(1.5, requires_grad=True)
    loss, parts = total_loss(logits, targets, aux={"balance": (extra, 0.1)})
    ce = token_cross_entropy(logits, targets)
    assert torch.allclose(loss, ce + 0.1 * extra)
    assert "balance" in parts


def test_overfit_loss_falls():
    torch.manual_seed(0)
    text = "to be or not to be that is the question " * 30
    tok = CharTokenizer.fit(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    block = 16
    model = GPT(
        ModelConfig(
            vocab_size=tok.vocab_size,
            block_size=block,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
            bias=False,
            norm="rmsnorm",
            pos_encoding="rope",
        )
    )
    x = ids[:block].unsqueeze(0)
    y = ids[1 : block + 1].unsqueeze(0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    with torch.no_grad():
        first = token_cross_entropy(model(x).logits, y).item()
    for _ in range(40):
        loss = token_cross_entropy(model(x).logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        last = token_cross_entropy(model(x).logits, y).item()
    assert last < first - 0.5


def test_configs_load_and_corpus_covers_the_window():
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
    assert len(set(text)) == 65
    for name in ("a_gpt.yaml", "a_gpt_cpu.yaml", "a_gpt_nanogpt.yaml"):
        cfg = load_run_config(ROOT / "configs" / name)
        val_tokens = int(len(text) * (1.0 - cfg.train_frac))
        assert val_tokens > cfg.model.block_size
    base = load_run_config(ROOT / "configs" / "a_gpt.yaml")
    ref = load_run_config(ROOT / "configs" / "a_gpt_nanogpt.yaml")
    assert base.model.norm == "rmsnorm" and base.model.pos_encoding == "rope"
    assert ref.model.norm == "layernorm" and ref.model.pos_encoding == "learned"
    assert base.model.n_layer == ref.model.n_layer == 6
    assert base.model.n_embd == ref.model.n_embd == 384
