"""The product path: a few real training steps write a checkpoint that samples."""

from pathlib import Path

import torch

from envoy.checkpoint import load_model
from envoy.config import TrainConfig, RunConfig
from envoy.infer.engine import generate
from envoy.model.config import ModelConfig
from envoy.train.loop import train


def test_three_steps_write_metrics_and_a_loadable_checkpoint(tmp_path: Path):
    text_path = tmp_path / "tiny.txt"
    text_path.write_text("to be or not to be that is the question " * 40, encoding="utf-8")
    cfg = RunConfig(
        run_name="smoke",
        seed=1,
        device="cpu",
        dtype="float32",
        model=ModelConfig(
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
            bias=False,
            norm="rmsnorm",
            pos_encoding="rope",
        ),
        data_path=str(text_path),
        train_frac=0.9,
        train=TrainConfig(
            batch_size=4,
            grad_accum=2,
            max_steps=2,
            eval_interval=1,
            eval_batches=2,
            log_interval=1,
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=1,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            grad_clip=1.0,
        ),
        temperature=1.0,
        top_k=0,
        max_new_tokens=4,
        out_dir=str(tmp_path / "run"),
    )
    ckpt = train(cfg)
    assert ckpt.is_file()
    metrics = (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics) >= 3
    model, tokenizer, _payload = load_model(ckpt, torch.device("cpu"))
    ids = tokenizer.encode("to be")
    out = generate(model, torch.tensor([ids]), max_new_tokens=3, greedy=True)
    assert out.shape == (1, len(ids) + 3)
    assert tokenizer.decode(out[0].tolist()).startswith("to be")
