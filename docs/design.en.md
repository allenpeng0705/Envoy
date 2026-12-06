# Design

This version is a dense GPT and a product shell around it: one config file selects the block, one trainer, one sampler. Later stages change a submodule. They do not get a new trainer.

The diagrams below follow the numbered steps in the code. Shapes are the teaching model in `configs/a_gpt.yaml`: batch `B`, time `T` ≤ 256, width `C` = 384, 6 layers, 6 heads, head width 64, vocabulary 65. `configs/b_moe.yaml` uses the same shape and swaps the MLP for 4 experts, top-1. `--scale` changes the layer count and `C`. It does not change these diagrams. `configs/a_gpt_deepseek.yaml` keeps this block and replaces the 65-character vocabulary with DeepSeek-V3's byte-level BPE, 128,815 rows.

## From text to the residual stream

The token table and the position signal meet in two different places. The default configs (`a_gpt.yaml`, `a_gpt_deepseek.yaml`) never add a position vector to `x`. Position is a rotation of Q and K inside each attention layer. Only `configs/a_gpt_nanogpt.yaml` has a learned position matrix, and that one is added once, immediately after the token lookup.

```mermaid
flowchart TB
  text["raw text"] --> kind{"data.tokenizer"}
  kind -->|char| chars["fit on the file. 65 sorted characters. One id per character. ROMEO: is six ids."]
  kind -->|deepseek| bpe["load data/deepseek-v3/tokenizer.json. 128815 published ids. ROMEO: is 3674, 10259, 49, 28. 你好 is 30594. No BOS is inserted."]
  chars --> ids["token ids, shape (B, T). A training window and an inference prompt are both this tensor."]
  bpe --> ids

  init["init, before step 0. tok_emb.weight is drawn from N(0, 0.02), shape (V, 384). V is 65 or 128815. tie_embeddings makes lm_head.weight this same storage."] --> lookup
  ids --> lookup["lookup. Row i is copied out. A one-hot vector times the table is the same row. x is (B, T, 384) and still carries token content only."]

  lookup --> branch{"pos_encoding"}

  branch -->|rope, the default| pos0["pos0. Training uses 0. Cached generation uses cache.n_seen, how many tokens are already in K and V."]
  pos0 --> every["inside every one of the 6 layers, after Q, K, V are split"]
  every --> cs["positions = pos0 .. pos0+T-1. cos and sin are computed for this call, shape (T, 64). They are not parameters and they are not saved."]
  cs --> rot["Q and K become q*cos + rotate_half(q)*sin. V is not rotated. Nothing is added to x."]

  branch -->|learned, a_gpt_nanogpt.yaml only| ptable["pos_emb.weight, shape (256, 384). Random at init. Trained by the same AdamW step as the token table."]
  ptable --> add["once, before dropout and before any block: x = x + pos_emb(positions). Legal positions are 0..255."]

  rot --> rest["dropout, then layers 1..6, then final RMSNorm. The stream stays (B, T, 384)."]
  add --> rest
  rest --> head["LM head. Each 384-vector is dotted with every row of tok_emb.weight. Logits are (B, T, V)."]
  head --> step["one training step. The next-token loss updates the rows this batch read, and the layer weights, together."]
  step --> file["one checkpoint, ckpt.pt. The trained table is model.state_dict key tok_emb.weight. The tokenizer dict sits beside it."]
  file --> infer["inference. A fresh GPT allocates a new random table. load_state_dict copies the trained rows over it. encode, lookup, and decode then use that loaded table."]
```

Initialization only supplies a legal `(V, 384)` tensor. Step 0 looks those random rows up, runs the layers, and gets a high loss. The same rows are what inference reads after `load_state_dict`. Rows whose ids never appear in the corpus stay at the initial draw. On TinyShakespeare the DeepSeek vocabulary uses 12,182 of its 128,815 rows.

## 1. `GPT.forward`

Logit `[b, t]` is the distribution of the token after input token `t`. This function does not shift the sequence. The data loader already put the next character in `y`.

```mermaid
flowchart TB
  ids["1. token ids (B, T)"] --> emb["2. embedding lookup (B, T, 384)"]
  emb --> pos["3. default: leave x unchanged. Position is RoPE on Q and K. nanoGPT config: add a learned table (256, 384)"]
  pos --> drop["4. dropout on the embedding"]
  drop --> stack["5. layer 1 through layer 6. Weights are not shared. Every layer sees the same token positions."]
  stack --> ln["6. final RMSNorm (B, T, 384)"]
  ln --> head["6. LM head (B, T, 65). Tied: this matrix is the embedding table."]
  stack --> clock["7. if a cache exists, n_seen = pos0 + T. Once per forward, not once per layer."]
```

## The six layers

Layers 1 through 6 have the same structure and do not share weights. Each one reads and writes a residual stream of shape `(B, T, 384)`. The position index `pos0` is the same in every layer. A layer's attention and MLP side outputs are added onto `x`. They do not replace it.

```mermaid
flowchart TB
  ids["token ids (B, T)"] --> emb["tok_emb.weight (V, 384). Copy one row per id. x is (B, T, 384)."]
  emb --> drop["dropout on x. Default p is 0."]
  drop --> L1["Layer 1. 1,770,240 parameters. Its own RMSNorm, c_attn, c_proj, MLP."]
  L1 --> L2["Layer 2. Same boxes, a different copy of every weight."]
  L2 --> L3["Layer 3"]
  L3 --> L4["Layer 4"]
  L4 --> L5["Layer 5"]
  L5 --> L6["Layer 6. Output is still (B, T, 384)."]
  L6 --> lnf["ln_f. RMSNorm weight (384,), started at 1."]
  lnf --> head["lm_head. Dot x with each row of tok_emb.weight. Logits (B, T, V)."]
```

One dense layer, with `bias: false`, holds these tensors. `c_proj` in both branches is initialized at `0.02 / sqrt(2 * 6)`.

| Tensor | Shape | Parameters |
|---|---|---:|
| `ln_1.weight` | `(384,)` | 384 |
| `attn.c_attn.weight` | `(1152, 384)` | 442,368 |
| `attn.c_proj.weight` | `(384, 384)` | 147,456 |
| `ln_2.weight` | `(384,)` | 384 |
| `mlp.c_fc.weight` | `(1536, 384)` | 589,824 |
| `mlp.c_proj.weight` | `(384, 1536)` | 589,824 |
| one layer | | 1,770,240 |
| six layers | | 10,621,440 |
| `tok_emb.weight`, tied, `V = 65` | `(65, 384)` | 24,960 |
| `ln_f.weight` | `(384,)` | 384 |
| whole dense model | | 10,646,784 |

`configs/b_moe.yaml` keeps this attention and replaces the MLP row with a gate `(4, 384)` plus four copies of `c_fc` and `c_proj`. Diagram 6 is that replacement. The DeepSeek vocabulary changes only the `(V, 384)` table.

## 2. One residual block

Pre-norm. The skip is the raw `x`. If a branch outputs 0, the layer changes nothing. A dropped MoE token still keeps this skip.

```mermaid
flowchart TB
  x["skip: raw x (B, T, 384). This tensor is what the next add writes onto."] --> ln1
  ln1["ln_1. float32. mean_square = mean(x^2) over the 384 channels. y = x * rsqrt(mean_square + 1e-5) * weight. weight shape (384,), init 1. No mean is subtracted."] --> cattn
  cattn["c_attn. (B, T, 384) times (1152, 384) gives (B, T, 1152). No bias."] --> qkv
  qkv["split the last axis into Q, K, V. Each (B, T, 384)."] --> heads
  heads["view (B, T, 6, 64), transpose to (B, 6, T, 64). Six heads, no new weights."] --> rope
  rope["RoPE on Q and K. V stays. Detail in diagram 3."] --> scores
  scores["scores = Q K^T / 8. Shape (B, 6, T, T). sqrt(64) = 8."] --> mask
  mask["strict upper triangle = -inf. Diagram 4."] --> sm
  sm["softmax over the key axis. Dropout on these weights only while training."] --> mix
  mix["weights times V. (B, 6, T, 64)."] --> cat
  cat["transpose, contiguous, view. Back to (B, T, 384)."] --> ap
  ap["attn.c_proj. weight (384, 384). Then dropout on this branch."] --> add1
  x --> add1["x = x + attention. Shape stays (B, T, 384)."]
  add1 --> ln2
  ln2["ln_2. A second RMSNorm, its own weight (384,)."] --> fc
  fc["mlp.c_fc. weight (1536, 384). Each position is multiplied alone. (B, T, 1536)."] --> gelu
  gelu["exact GELU: 0.5 * h * (1 + erf(h / sqrt(2)))."] --> mp
  mp["mlp.c_proj. weight (384, 1536). Back to (B, T, 384). Then dropout."] --> add2
  add1 --> add2["x = x + MLP. This is the input of the next layer."]
```

`c_proj` in both branches is initialized at `0.02 / sqrt(2 * n_layer)`, because each block adds two random branches.

## 3. Multi-head attention

`CausalSelfAttention.forward`. One projection, then a view that splits the channels. The six heads do not share scores.

```mermaid
flowchart TB
  xin["x after ln_1 (B, T, 384)"] --> fused["c_attn (1152, 384)"]
  fused --> Q["Q (B, T, 384). The question."]
  fused --> K["K (B, T, 384). The address."]
  fused --> V["V (B, T, 384). The content. Not rotated."]
  Q --> Qh["Q per head (B, 6, T, 64)"]
  K --> Kh["K per head (B, 6, T, 64)"]
  V --> Vh["V per head (B, 6, T, 64)"]
  Qh --> Qr["rotated Q"]
  Kh --> Kr["rotated K. Stored this way if a cache is on."]
  Qr --> S["score_ij = dot(Q_i, K_j) / 8"]
  Kr --> S
  S --> M["mask, softmax, dropout. Diagram 4."]
  Vh --> Y["Y = weights @ V. (B, 6, T, 64)"]
  M --> Y
  Y --> back["concat heads to (B, T, 384), then c_proj (384, 384)"]
```

RoPE runs on each head vector of length 64. Pair `i` (32 pairs, `i = 0 .. 31`) has frequency `10000^(-2i / 64)`. Low pairs turn slowly. The angles are computed in float32 from the absolute positions `pos0 .. pos0+T-1`, then duplicated so the two halves line up.

```mermaid
flowchart LR
  vec["one head vector (64)"] --> split["first 32 numbers are x1, last 32 are x2"]
  split --> rh["rotate_half: (x1, x2) becomes (-x2, x1)"]
  pos["position t, shared by all 6 heads"] --> ang["angle_i = t * 10000^(-2i / 64)"]
  ang --> table["cos and sin, each length 64"]
  vec --> apply["out = vector * cos + rotate_half(vector) * sin"]
  rh --> apply
  table --> apply
```

Cached K is stored after this rotation. The next decode step rotates only the new token's K and must not rotate the cached keys again. V is never rotated: position changes how a value is addressed, and the stored value itself stays the content written at that step.

## 4. Scores, mask, softmax, values

`_attend`. `Q` is `(B, 6, Tq, 64)`. `K` and `V` are `(B, 6, Tk, 64)`. During training `Tq = Tk = T`.

```mermaid
flowchart TB
  qk["1. scores = Q K^T / sqrt(64). Shape (B, 6, Tq, Tk)"] --> mask["2. future scores = -inf, before the softmax"]
  mask --> sm["3. softmax over keys. Each query's weights sum to 1."]
  sm --> drop["4. dropout on the weights, training only"]
  drop --> mix["5. weights times V. Result (B, 6, Tq, 64)"]
```

A square mask, four positions. A cell holds a real score, or `-inf`, which the softmax turns into weight 0.

| query \ key | k0 | k1 | k2 | k3 |
|---|---|---|---|---|
| q0 | score | -inf | -inf | -inf |
| q1 | score | score | -inf | -inf |
| q2 | score | score | score | -inf |
| q3 | score | score | score | score |

One new decode token has `Tq = 1` and may read the whole cache, including itself, so that call applies no mask. A chunk appended to a cache lets query `i` read keys only through `past + i`.

## 5. Dense MLP

One expert is this module. Hidden width is `4 * 384 = 1536`. The MLP does not look at other positions.

```mermaid
flowchart LR
  xin["one position (384). The other T-1 positions are a separate multiply."] --> fc["c_fc. weight (1536, 384). Result (1536)."]
  fc --> g["GELU. 0.5 * h * (1 + erf(h / sqrt(2))). Smooth at 0."]
  g --> proj["c_proj. weight (384, 1536). Result (384)."]
  proj --> d["dropout on this branch. The residual skip is not dropped."]
```

At `(B, T, 384)` those two linears are batched, so the stored tensors are `(B, T, 1536)` and then `(B, T, 384)`. Token `t` still cannot read token `t-1` inside this function. Attention already did the mixing across time. The MLP mixes the 384 channels of one position. `configs/b_moe.yaml` runs this same four-step module as one expert and selects it with the router in diagram 6.

`configs/a_gpt_swiglu.yaml` keeps this block and replaces the GELU expansion with SwiGLU. The hidden width drops from 1536 to 1024, so the three matrices have the same parameter count as the two GELU matrices. With the 65-character vocabulary the model is still 10,646,784 parameters. An MoE expert is this same module, so the gate appears in every expert when `ffn: swiglu`.

```mermaid
flowchart LR
  x["one position (384)"] --> up["c_fc up projection (1024, 384)"]
  x --> gate["c_gate (1024, 384)"]
  gate --> silu["SiLU: g * sigmoid(g)"]
  up --> prod["elementwise product (1024)"]
  silu --> prod
  prod --> down["c_proj (384, 1024). Result (384). Then dropout on this branch."]
```

## 6. Switch MoE

`envoy/model/moe.py`, used when `mlp: moe`. Attention is unchanged. Teaching config: `E = 4`, `K = 1`, `capacity_factor = 0`, jitter `0.01`.

```mermaid
flowchart TB
  flat["1. (B, T, 384) flattens to (N, 384). N = B * T"] --> jitter["2. training only: multiply the gate input by Uniform(0.99, 1.01). Then Linear 384 to 4, no bias. Logits (N, 4)"]
  jitter --> p["3. softmax over experts. Row P sums to 1."]
  p --> top["4. top-1 value and expert id. A tie keeps the lowest index, which is expert 0."]
  top --> f["5. f_i = times expert i was chosen / (N * K). Gradient stopped."]
  p --> aux["6. balance = 4 * sum(f_i * mean P_i). About 1 when spread out, toward 4 if every token picks the same expert."]
  f --> aux
  top --> run["7. y = P_chosen * expert(x). The other three experts do not run for this token. Multiply by P, do not renormalize."]
  run --> back["8. reshape to (B, T, 384) and add onto the residual"]
  aux --> loss["trainer adds moe_aux_weight 0.01 times the mean of this term across the 6 layers"]
```

`capacity_factor = 0` runs every assigned token. Above 0, each expert keeps at most `max(1, ceil(factor * N * K / E))` tokens, the ones with the highest gate probability. The `K` is there because each token asks for `K` slots. `expert_counts` is the assignment before that drop.

`configs/b_moe.yaml` leaves the extra knobs at their defaults: router `switch`, no shared expert, every layer routes, and the feed-forward width follows `ffn`. `configs/b_moe_flex.yaml` is the same depth and width with the knobs a larger mixture uses. The first layer is one MLP (`n_dense_layers: 1`). The other layers route top-2 among 8 SwiGLU experts of hidden width 256, and add one shared expert that every token runs with weight 1. A token the router drops still keeps that shared output. The router itself is `SwitchRouter`. A later router replaces that module and returns the same chosen probabilities, expert ids, balance term, and assignment counts.

## 7. Batch and loss

```mermaid
flowchart LR
  corpus["character ids, length about 1.1M"] --> window["1. random start i"]
  window --> x["2. x = ids i .. i+T-1"]
  window --> y["2. y = ids i+1 .. i+T"]
  x --> model["GPT"]
  model --> logits["logits (B, T, 65)"]
  logits --> ce["cross-entropy. No second shift. Token t predicts y t."]
  y --> ce
```

The loss flattens `(B, T, 65)` and the targets, then takes the mean of `-log softmax(logits)[y]`. Stage B adds `0.01 * balance` through `total_loss`.

## 8. Generate

```mermaid
flowchart TB
  prompt["prompt ids (1, T)"] --> prefill["prefill: all layers write K and V. K is stored after RoPE."]
  prefill --> last["1. read logits at the last position (1, 65)"]
  last --> pick["2. greedy argmax, or temperature, then top-k, then one sample"]
  pick --> append["3. append that id. The next call sends this id, not the whole prompt."]
  append --> step["one new query against the cached keys. n_seen advances by 1."]
  step --> last
```

`use_cache` off recomputes the last `block_size` tokens every step, which is what nanoGPT does. Learned positions exist only for `0 .. 255`. When that window is full, generation recomputes the tail instead of asking for position 256.

## Module map

| Path | Role |
|---|---|
| `envoy/model/moe.py` | Switch router, experts, balance loss. Stage B. |
| `envoy/model/blocks.py` | Norm, RoPE, multi-head attention, MLP, residual block. Numbered steps. |
| `envoy/model/gpt.py` | Token embedding, stack of blocks, LM head, weight tying. |
| `envoy/model/cache.py` | Inference K/V memory. |
| `envoy/train/data.py` | Character corpus, the one-character shift. |
| `envoy/train/losses.py` | Cross-entropy plus the MoE balance term when the model returns one. |
| `envoy/train/loop.py` | AdamW, warmup, cosine, grad clip, checkpoints. |
| `envoy/infer/engine.py` | Sample with a cache, or recompute like nanoGPT. |
| `envoy/eval/profile.py` | Parameter count and the `6N` FLOP estimate. |
| `configs/a_gpt.yaml` | Dense baseline. Do not retune it for a later stage. |
| `configs/b_moe.yaml` | Same width as the baseline, MLP replaced by four top-1 experts. |
| `envoy/model/scales.py` | `--scale` presets. Teaching keeps the YAML. `v4-flash`, `v4-pro`, and `k3` copy that paper's depth and hidden size. |

## What was taken from nanoGPT

The training batch is a random window and a copy shifted by one character. The loss does not shift again. Matrices start at `N(0, 0.02)`. Residual output projections (`c_proj`) are rescaled by `1/sqrt(2 * n_layer)`. AdamW decays parameters with two or more dimensions. The learning rate warms up linearly and then decays on a cosine. The character vocabulary is the set of symbols in the file.

nanoGPT's model always uses learned absolute positions, LayerNorm, and a bias on the linears. That recipe is `configs/a_gpt_nanogpt.yaml`. The default block is RMSNorm, RoPE, and no linear bias, because that is the block DeepSeek starts from. Attention is written as scores, mask, softmax, and a mix of values, instead of a single `scaled_dot_product_attention` call, so each of those tensors can be named while reading.

## Teaching size and production size

Steps 4 and 5 are the inside of one layer. They run once for every layer, and the next layer receives that output. The teaching diagram is `configs/a_gpt.yaml`. The production diagram is that same decoder with DeepSeek's layer counts and the block choices we share with them: RoPE, SwiGLU, pre-norm RMSNorm, no linear bias, and a causal mask. Count it with `configs/a_gpt_swiglu.yaml --scale v4-pro`. `v4-flash` and `k3` use that drawing with another layer count.

### Teaching

Six layers, width 384, 6 heads, context 256, 65 characters. This is the shape that trains.

```mermaid
flowchart TB
  t1["1. Text to ids. 65 characters. One window is (B, T), and T is at most 256."]
  t2["2. Read one row per id. The table is (65, 384). The stream x is (B, T, 384)."]
  t3["3. Walk 6 layers. Layer 1's output is layer 2's input. The layers do not share weights."]
  t4["4. Attention. RMSNorm, then Q, K, and V. 6 heads, 64 numbers each. RoPE rotates Q and K. Future keys are hidden. Mix the values, then add that result onto x."]
  t5["5. Feed-forward. RMSNorm, then 384 to 1536, GELU, and back to 384. Add that result onto x. The skip around this branch is kept."]
  t6["6. After the last layer, one more RMSNorm and the tied head. Logits are (B, T, 65). Position t scores the next token."]
  t7["7. The next-token loss updates the embedding rows and the layers together. 10,646,784 parameters. The checkpoint stores both."]
  t1 --> t2 --> t3 --> t4 --> t5 --> t6 --> t7
```

### Production

Same seven steps, lined up with DeepSeek where this block already can. Depth and width come from DeepSeek-V4-Pro: 61 layers, hidden 7168. Position encoding is RoPE, the same rotation used in the teaching model and in DeepSeek. The activation is SwiGLU, the feed-forward DeepSeek uses. Around both branches the block is the one they use too: RMSNorm before the branch, add the branch onto the un-normalized stream, no linear bias, and a causal mask. The head stays 64 wide, so there are 7168 / 64 = 112 heads. SwiGLU's hidden width is 19115, the integer nearest `8 * 7168 / 3`.

```mermaid
flowchart TB
  p1["1. Text to ids. The scale keeps the YAML vocabulary. This count uses 65 characters. T is at most 256."]
  p2["2. Read one row per id. The table is (65, 7168). The stream x is (B, T, 7168)."]
  p3["3. Walk 61 layers, DeepSeek-V4-Pro's depth. v4-flash walks 43. k3 walks 93. Weights are not shared."]
  p4["4. Attention. RMSNorm first. 112 heads of 64. RoPE rotates Q and K. Future keys are hidden. Mix the values and add that result onto x. No bias on the linear maps."]
  p5["5. Feed-forward. RMSNorm first. SwiGLU: 7168 to 19115, a gate with SiLU, back to 7168. Add that result onto x."]
  p6["6. Final RMSNorm and the tied head. Logits are (B, T, 65). Position t scores the next token."]
  p7["7. profile counts 37,612,108,800 parameters. train stops before it allocates them."]
  p1 --> p2 --> p3 --> p4 --> p5 --> p6 --> p7
```

`v4-flash` is this drawing at 43 layers and width 4096: 64 heads, SwiGLU hidden 10923, and 8,657,842,176 parameters. `k3` is the 61-layer drawing extended to 93 layers, 57,342,802,944 parameters. DeepSeek's papers also use compressed attention, many narrow experts, an untied table padded to 129,280, and a context of about a million tokens. Those are printed by `profile` and are not steps in this drawing.

| Scale | Layers | Hidden size | SwiGLU dense block, vocab 65 | Paper total |
|---|---:|---:|---:|---:|
| `teaching` | 6 | 384 | 10,646,784, and that config is still GELU | |
| `v4-flash` | 43 | 4,096 | 8,657,842,176 | 284 billion |
| `v4-pro` | 61 | 7,168 | 37,612,108,800 | 1.6 trillion |
| `k3` | 93 | 7,168 | 57,342,802,944 | 2.78 trillion |

## Vocabulary

The diagram at the top of this file draws this path with shapes. `data.tokenizer: char` fits one id per character in the file. That is the baseline, 65 rows. `data.tokenizer: deepseek` loads `data/deepseek-v3/tokenizer.json`, the byte-level BPE published with DeepSeek-V3. DeepSeek-V4 uses those same merges for ordinary text. `"ROMEO:"` is four ids, `[3674, 10259, 49, 28]`. `"你好"` is one id, `30594`. The embedding is still a row lookup, now with 128,815 rows of width 384, and the LM head stays tied to that table. Their `config.json` lists 129,280 because the table is padded to a multiple of 128. Those extra rows are not tokens, so this model does not allocate them.

## What a later stage is allowed to touch

- Stage B is `envoy/model/moe.py`. It replaces `MLP` and adds `balance` through `total_loss(..., aux=...)`. Attention stays dense. `envoy profile` on `configs/a_gpt.yaml` and `configs/b_moe.yaml` is the check that stored parameters rise while FLOPs per token do not.
- Stage C first shares K/V across groups of query heads, then compresses them. The head reshape is step 3 of `CausalSelfAttention.forward`.
- Stage D ties a middle slice of `self.blocks` and runs it more than once, starting from a checkpoint of this model, not from random weights.

## Done for this stage

- Tests cover the mask, the cache against a full forward, a memorization of one window, and a 2-step train that reloads.
- `envoy profile` writes `runs/<name>/profile.json`.
- A 40-step CPU smoke of `configs/a_gpt_cpu.yaml` is recorded in `notes/a_gpt.en.md`. It is a pipeline check, not a finished Shakespeare model. The baseline config is the one to train when you want that.
