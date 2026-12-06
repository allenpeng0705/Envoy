"""DeepSeek-V3's published vocabulary, loaded rather than trained."""

from pathlib import Path

import pytest

from envoy.config import load_run_config
from envoy.model.config import ModelConfig
from envoy.model.count import parameter_counts
from envoy.train.tokenizer import DEEPSEEK_TOKENIZER_PATH, DeepSeekTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / DEEPSEEK_TOKENIZER_PATH


@pytest.mark.skipif(not TOKENIZER.is_file(), reason="DeepSeek tokenizer.json is not downloaded")
def test_deepseek_ids_match_the_published_vocabulary():
    tok = DeepSeekTokenizer.load(str(TOKENIZER))
    assert tok.vocab_size == 128815
    assert tok.encode("ROMEO:") == [3674, 10259, 49, 28]
    assert tok.encode("你好") == [30594]
    assert tok.decode(tok.encode("First Citizen:")) == "First Citizen:"
    assert tok.last_skipped == 0


def test_deepseek_config_keeps_the_teaching_block_and_grows_only_the_table():
    base = load_run_config(ROOT / "configs" / "a_gpt.yaml")
    cfg = load_run_config(ROOT / "configs" / "a_gpt_deepseek.yaml")
    assert base.tokenizer == "char"
    assert cfg.tokenizer == "deepseek"
    assert cfg.model.n_layer == base.model.n_layer == 6
    assert cfg.model.n_embd == base.model.n_embd == 384
    char = ModelConfig(
        vocab_size=65, block_size=256, n_layer=6, n_head=6, n_embd=384,
        tie_embeddings=True,
    )
    bpe = ModelConfig(
        vocab_size=128815, block_size=256, n_layer=6, n_head=6, n_embd=384,
        tie_embeddings=True,
    )
    assert parameter_counts(char)["parameters"] == 10_646_784
    assert parameter_counts(bpe)["parameters"] == 60_086_784
