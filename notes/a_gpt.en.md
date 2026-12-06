# Stage A notes

Read this next to the numbered steps in `envoy/model/blocks.py` and `envoy/model/gpt.py`.

## One token's forward

`x` is the residual stream, shape `(B, T, C)`.

```
x = token_embedding[ids]
x = x + attention(norm(x))
x = x + mlp(norm(x))          # this line, N times
logits = lm_head(norm(x))     # (B, T, vocab)
```

Attention, for each head:

```
scores = Q K^T / sqrt(head_dim)          # (B, H, T, T)
scores[future] = -inf
weights = softmax(scores, dim=keys)
out = weights V
```

`head_dim = C / n_head`. The scale stops the dot product from growing with `head_dim`, which would saturate the softmax. A token at position `t` reads keys `0..t` and no later key. The target at `t` is the next character, and that shift is done in `get_batch`, not in the model.

RoPE rotates Q and K by an angle that depends on position. V is not rotated. The default block uses RoPE. `configs/a_gpt_nanogpt.yaml` adds a learned position vector to `x` instead, which is nanoGPT's `wpe`.

## Parameter count of the baseline

`configs/a_gpt.yaml` after the tokenizer sets `vocab = 65`. Embeddings are tied, so the LM head is not a second copy. RoPE has no position table. RMSNorm has a scale and no bias. Linears have no bias.

| Piece | Count |
|---|---|
| Token embedding, tied | `65 * 384 = 24,960` |
| One layer: 2 norms + QKV + attention out + MLP up + MLP down | `1,770,240` |
| Six layers | `10,621,440` |
| Final norm | `384` |
| Total | `10,646,784` |

`envoy profile` prints the same total. `active_parameters` equals it because every weight is used on every token. That column is the one stage B has to shrink relative to the stored count.

Training FLOPs per token, the nanoGPT / PaLM estimate:

```
6N + 12 * L * H * Q * T = 70,958,592
```

Inference drops the backward:

```
2N + 4 * L * H * Q * T = 23,652,864
```

`N` is `flops_n()`: all stored weights when there is no learned position table.

## First measured run

Machine: this CPU, `configs/a_gpt_cpu.yaml` (4 layers, width 128, context 128, 795,904 parameters), 40 optimizer steps, seed 1337. A uniform distribution over 65 characters has loss `ln(65) ≈ 4.174`. The untrained model sits just above that. Forty steps is enough to see the loss move, and not enough to call the model trained.

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 4.201 | 4.201 |
| 25 | 2.792 | 2.827 |
| 40 | 2.729 | 2.703 |

One forward+backward of that small model, batch 16, was about 0.038 s (about 53,000 tokens/s) without Adam. The log during the 40 steps reported roughly 35,000–50,000 tokens/s including the optimizer. The 10.6M baseline was not trained here. Train it with `configs/a_gpt.yaml` and append a row to this table.

## Failure modes

- The mask is off by one, so a token sees the future and the loss falls for a dishonest reason. `test_future_tokens_do_not_change_past_logits` is the guard.
- Both the data loader and the loss shift the target. The model then predicts two characters ahead.
- Cached K is rotated a second time. The cache test against a full forward fails.
- `n_seen` advances inside the layer loop, so layer 2 uses the wrong position.
- Residual projections stay at std 0.02. Variance grows with depth. The init rescales every `c_proj`.
- Gradient accumulation forgets to divide the loss, which multiplies the learning rate.
