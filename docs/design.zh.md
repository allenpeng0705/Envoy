# 设计

这一版是一个稠密 GPT，以及包在它外面的产品壳：一份配置决定用哪种块，一个训练器，一个采样器。后面的阶段替换一个子模块，不另写训练器。

下面的图按代码里的步骤编号来画。形状是 `configs/a_gpt.yaml` 的教学模型：batch `B`，时间 `T` ≤ 256，宽度 `C` = 384，6 层，6 个头，头宽 64，词表 65。`configs/b_moe.yaml` 用同一形状，把 MLP 换成 4 个专家、top-1。`--scale` 改的是层数和 `C`，不改这些图的结构。`configs/a_gpt_deepseek.yaml` 留着这个块，把 65 个字符的词表换成 DeepSeek-V3 的字节级 BPE，128,815 行。

## 从文本到残差流

token 表和位置信号在两个不同的地方汇合。默认配置（`a_gpt.yaml`、`a_gpt_deepseek.yaml`）不把位置向量加到 `x` 上。位置是每一层注意力里对 Q 和 K 的旋转。只有 `configs/a_gpt_nanogpt.yaml` 有一张学出来的位置矩阵，而且只在查出 token 之后加一次。

```mermaid
flowchart TB
  text["原始文本"] --> kind{"data.tokenizer"}
  kind -->|char| chars["在文件上拟合。65 个排好序的字符。一个字符一个编号。ROMEO: 是六个编号。"]
  kind -->|deepseek| bpe["读取 data/deepseek-v3/tokenizer.json。128815 个公布的编号。ROMEO: 是 3674、10259、49、28。你好是 30594。不插入 BOS。"]
  chars --> ids["token 编号，形状 (B, T)。训练窗口和推理时的提示都是这个张量。"]
  bpe --> ids

  init["第 0 步之前的初始化。tok_emb.weight 从 N(0, 0.02) 抽出，形状 (V, 384)。V 是 65 或 128815。tie_embeddings 让 lm_head.weight 就是这块存储。"] --> lookup
  ids --> lookup["查表。第 i 行被复制出来。one-hot 向量乘这张表得到的是同一行。x 是 (B, T, 384)，这时仍只有 token 内容。"]

  lookup --> branch{"pos_encoding"}

  branch -->|rope，默认| pos0["pos0。训练用 0。带缓存的生成用 cache.n_seen，也就是 K、V 里已经有多少 token。"]
  pos0 --> every["6 层里的每一层，在 Q、K、V 切开之后"]
  every --> cs["positions = pos0 .. pos0+T-1。为这一次调用计算 cos 和 sin，形状 (T, 64)。它们不是参数，也不保存。"]
  cs --> rot["Q 和 K 变成 q*cos + rotate_half(q)*sin。V 不旋转。没有任何东西加到 x 上。"]

  branch -->|learned，仅 a_gpt_nanogpt.yaml| ptable["pos_emb.weight，形状 (256, 384)。初始化时随机。和 token 表同一次 AdamW 更新。"]
  ptable --> add["只加一次，在 dropout 之前、任何块之前：x = x + pos_emb(positions)。合法位置是 0..255。"]

  rot --> rest["dropout，然后第 1 到第 6 层，然后最终 RMSNorm。这条流保持 (B, T, 384)。"]
  add --> rest
  rest --> head["语言模型头。每个 384 维向量和 tok_emb.weight 的每一行做点积。logits 是 (B, T, V)。"]
  head --> step["一个训练步。下一个 token 的损失更新这个 batch 读到的行，也更新各层权重，同一次完成。"]
  step --> file["一个检查点 ckpt.pt。训练后的表是 model.state_dict 里的 tok_emb.weight。分词器的字典放在旁边。"]
  file --> infer["推理。新建一个 GPT，会再分配一张随机表。load_state_dict 用训练好的行覆盖它。然后 encode、查表、decode 用的都是这张载入的表。"]
```

初始化只提供一个形状合法的 `(V, 384)` 张量。第 0 步查出这些随机行，跑过各层，损失会很高。`load_state_dict` 之后，推理读的就是这些同一行。语料里从未出现的编号保持初始的随机值。TinyShakespeare 上，DeepSeek 词表的 128,815 行里用到了 12,182 行。

## 1. `GPT.forward`

logit `[b, t]` 是输入 token `t` 的下一个 token 的分布。这个函数不错位。数据加载器已经把下一个字符放进了 `y`。

```mermaid
flowchart TB
  ids["1. token 编号 (B, T)"] --> emb["2. 查 embedding (B, T, 384)"]
  emb --> pos["3. 默认：x 不动。位置是 Q、K 上的 RoPE。nanoGPT 配置：加上学习到的位置表 (256, 384)"]
  pos --> drop["4. 对 embedding 做 dropout"]
  drop --> stack["5. 第 1 层到第 6 层。层与层不共享权重。每一层看到的 token 位置相同。"]
  stack --> ln["6. 最终 RMSNorm (B, T, 384)"]
  ln --> head["6. 语言模型头 (B, T, 65)。权重绑定：这张矩阵就是 embedding 表。"]
  stack --> clock["7. 如果有缓存，n_seen = pos0 + T。每次前向拨一次，不是每一层拨一次。"]
```

## 六层

第 1 层到第 6 层结构相同，权重不共享。每一层读和写的残差流都是 `(B, T, 384)`。位置下标 `pos0` 在每一层都相同。一层的注意力和 MLP 是加回 `x` 的支路，不会把 `x` 换掉。

```mermaid
flowchart TB
  ids["token 编号 (B, T)"] --> emb["tok_emb.weight (V, 384)。每个编号复制一行。x 是 (B, T, 384)。"]
  emb --> drop["对 x 做 dropout。默认 p 是 0。"]
  drop --> L1["第 1 层。1,770,240 个参数。自己的 RMSNorm、c_attn、c_proj、MLP。"]
  L1 --> L2["第 2 层。同样的盒子，每一份权重都是另一份。"]
  L2 --> L3["第 3 层"]
  L3 --> L4["第 4 层"]
  L4 --> L5["第 5 层"]
  L5 --> L6["第 6 层。输出仍是 (B, T, 384)。"]
  L6 --> lnf["ln_f。RMSNorm 的 weight 形状 (384,)，初始为 1。"]
  lnf --> head["lm_head。x 和 tok_emb.weight 的每一行做点积。logits (B, T, V)。"]
```

`bias: false` 时，一个稠密层里是这些张量。两条支路的 `c_proj` 都按 `0.02 / sqrt(2 * 6)` 初始化。

| 张量 | 形状 | 参数量 |
|---|---|---:|
| `ln_1.weight` | `(384,)` | 384 |
| `attn.c_attn.weight` | `(1152, 384)` | 442,368 |
| `attn.c_proj.weight` | `(384, 384)` | 147,456 |
| `ln_2.weight` | `(384,)` | 384 |
| `mlp.c_fc.weight` | `(1536, 384)` | 589,824 |
| `mlp.c_proj.weight` | `(384, 1536)` | 589,824 |
| 一层 | | 1,770,240 |
| 六层 | | 10,621,440 |
| `tok_emb.weight`，绑定，`V = 65` | `(65, 384)` | 24,960 |
| `ln_f.weight` | `(384,)` | 384 |
| 整个稠密模型 | | 10,646,784 |

`configs/b_moe.yaml` 留着这份注意力，把 MLP 那一行换成一个门 `(4, 384)` 再加上四份 `c_fc` 和 `c_proj`。图 6 就是这个替换。DeepSeek 词表只改 `(V, 384)` 那张表。

## 2. 一个残差块

Pre-norm。旁路是原始的 `x`。支路如果输出 0，这一层就什么都不改。MoE 丢掉的 token 仍然留着这条旁路。

```mermaid
flowchart TB
  x["旁路：原始 x (B, T, 384)。后面的加法写回的就是这个张量。"] --> ln1
  ln1["ln_1。float32。mean_square 是 384 个通道上的 mean(x^2)。y = x * rsqrt(mean_square + 1e-5) * weight。weight 形状 (384,)，初始为 1。不减均值。"] --> cattn
  cattn["c_attn。(B, T, 384) 乘 (1152, 384)，得到 (B, T, 1152)。没有 bias。"] --> qkv
  qkv["最后一维拆成 Q、K、V。各是 (B, T, 384)。"] --> heads
  heads["view 成 (B, T, 6, 64)，再转成 (B, 6, T, 64)。六个头，没有新权重。"] --> rope
  rope["只对 Q 和 K 做 RoPE。V 不动。细节在图 3。"] --> scores
  scores["scores = Q K^T / 8。形状 (B, 6, T, T)。sqrt(64) = 8。"] --> mask
  mask["严格上三角写成 -inf。图 4。"] --> sm
  sm["在 key 那一维上 softmax。这些权重只在训练时 dropout。"] --> mix
  mix["权重乘 V。(B, 6, T, 64)。"] --> cat
  cat["转置、contiguous、view。回到 (B, T, 384)。"] --> ap
  ap["attn.c_proj。weight (384, 384)。然后在这条支路上 dropout。"] --> add1
  x --> add1["x = x + 注意力。形状仍是 (B, T, 384)。"]
  add1 --> ln2
  ln2["ln_2。第二份 RMSNorm，自己的 weight (384,)。"] --> fc
  fc["mlp.c_fc。weight (1536, 384)。每个位置单独乘。(B, T, 1536)。"] --> gelu
  gelu["精确 GELU：0.5 * h * (1 + erf(h / sqrt(2)))。"] --> mp
  mp["mlp.c_proj。weight (384, 1536)。回到 (B, T, 384)。然后 dropout。"] --> add2
  add1 --> add2["x = x + MLP。这就是下一层的输入。"]
```

两条支路的 `c_proj` 都按 `0.02 / sqrt(2 * n_layer)` 初始化，因为每个块会加上两条随机支路。

## 3. 多头注意力

`CausalSelfAttention.forward`。一个投影，然后用 view 把通道切开。六个头不共享分数。

```mermaid
flowchart TB
  xin["ln_1 之后的 x (B, T, 384)"] --> fused["c_attn (1152, 384)"]
  fused --> Q["Q (B, T, 384)。提问。"]
  fused --> K["K (B, T, 384)。地址。"]
  fused --> V["V (B, T, 384)。内容。不旋转。"]
  Q --> Qh["每个头的 Q (B, 6, T, 64)"]
  K --> Kh["每个头的 K (B, 6, T, 64)"]
  V --> Vh["每个头的 V (B, 6, T, 64)"]
  Qh --> Qr["旋转后的 Q"]
  Kh --> Kr["旋转后的 K。开了缓存就按这个样子存。"]
  Qr --> S["score_ij = dot(Q_i, K_j) / 8"]
  Kr --> S
  S --> M["掩码、softmax、dropout。图 4。"]
  Vh --> Y["Y = 权重 @ V。(B, 6, T, 64)"]
  M --> Y
  Y --> back["把头拼成 (B, T, 384)，再过 c_proj (384, 384)"]
```

RoPE 作用在每个长 64 的头向量上。第 `i` 对（32 对，`i = 0 .. 31`）的频率是 `10000^(-2i / 64)`。低频转得慢。角度用绝对位置 `pos0 .. pos0+T-1` 在 float32 里算，然后复制一份，好和前后两半对齐。

```mermaid
flowchart LR
  vec["一个头向量 (64)"] --> split["前 32 个数是 x1，后 32 个数是 x2"]
  split --> rh["rotate_half：(x1, x2) 变成 (-x2, x1)"]
  pos["位置 t，6 个头共用"] --> ang["angle_i = t * 10000^(-2i / 64)"]
  ang --> table["cos 和 sin，各长 64"]
  vec --> apply["out = 向量 * cos + rotate_half(向量) * sin"]
  rh --> apply
  table --> apply
```

缓存里的 K 是旋转之后存的。下一步解码只旋转新 token 的 K，不能把缓存里的 key 再转一次。V 从不旋转：位置改变的是怎么去取一个 value，存下来的 value 仍是这一步写下的内容。

## 4. 分数、掩码、softmax、V

`_attend`。`Q` 是 `(B, 6, Tq, 64)`。`K` 和 `V` 是 `(B, 6, Tk, 64)`。训练时 `Tq = Tk = T`。

```mermaid
flowchart TB
  qk["1. scores = Q K^T / sqrt(64)。形状 (B, 6, Tq, Tk)"] --> mask["2. 未来的分数在 softmax 之前写成 -inf"]
  mask --> sm["3. 在 key 那一维上 softmax。每个 query 的权重和为 1。"]
  sm --> drop["4. 只在训练时对权重 dropout"]
  drop --> mix["5. 权重乘 V。结果 (B, 6, Tq, 64)"]
```

方阵掩码，四个位置。格子里要么是真实分数，要么是 `-inf`。softmax 会把 `-inf` 变成权重 0。

| query \ key | k0 | k1 | k2 | k3 |
|---|---|---|---|---|
| q0 | 分数 | -inf | -inf | -inf |
| q1 | 分数 | 分数 | -inf | -inf |
| q2 | 分数 | 分数 | 分数 | -inf |
| q3 | 分数 | 分数 | 分数 | 分数 |

解码一个新 token 时 `Tq = 1`，它可以读整段缓存，包括它自己，所以这次不加掩码。往缓存上追加一段时，第 `i` 个 query 只能读到下标 `past + i` 为止的 key。

## 5. 稠密 MLP

一个专家就是这个模块。隐层宽 `4 * 384 = 1536`。MLP 不看其他位置。

```mermaid
flowchart LR
  xin["一个位置 (384)。另外 T-1 个位置是各自的乘法。"] --> fc["c_fc。weight (1536, 384)。结果 (1536)。"]
  fc --> g["GELU。0.5 * h * (1 + erf(h / sqrt(2)))。在 0 处光滑。"]
  g --> proj["c_proj。weight (384, 1536)。结果 (384)。"]
  proj --> d["只在这条支路上 dropout。残差旁路不 dropout。"]
```

在 `(B, T, 384)` 上，这两个线性层是一起算的，所以存下来的张量先是 `(B, T, 1536)`，再回到 `(B, T, 384)`。token `t` 在这个函数里仍然读不到 token `t-1`。跨时间的混合已经在注意力里做完。MLP 混合的是一个位置上的 384 个通道。`configs/b_moe.yaml` 把这同样的四步当作一个专家，由图 6 的路由器选中它。

`configs/a_gpt_swiglu.yaml` 留着这个块，把 GELU 扩展换成 SwiGLU。隐层宽从 1536 降到 1024，三张矩阵和两张 GELU 矩阵的参数量相同。65 个字符的词表下，模型仍是 10,646,784 个参数。MoE 的专家就是这个模块，所以 `ffn: swiglu` 时每个专家里都有这个门。

```mermaid
flowchart LR
  x["一个位置 (384)"] --> up["c_fc 向上投影 (1024, 384)"]
  x --> gate["c_gate (1024, 384)"]
  gate --> silu["SiLU：g * sigmoid(g)"]
  up --> prod["逐元素相乘 (1024)"]
  silu --> prod
  prod --> down["c_proj (384, 1024)。结果 (384)。然后只在这条支路上 dropout。"]
```

## 6. Switch MoE

`envoy/model/moe.py`，`mlp: moe` 时使用。注意力不变。教学配置：`E = 4`，`K = 1`，`capacity_factor = 0`，抖动 `0.01`。

```mermaid
flowchart TB
  flat["1. (B, T, 384) 折成 (N, 384)。N = B * T"] --> jitter["2. 仅训练：给门的输入乘 Uniform(0.99, 1.01)。然后 Linear 384 到 4，没有 bias。logits (N, 4)"]
  jitter --> p["3. 在专家维上 softmax。一行 P 的和是 1。"]
  p --> top["4. top-1 的概率和专家编号。打平时留下下标最小的，也就是专家 0。"]
  top --> f["5. f_i = 专家 i 被选中的次数 / (N * K)。梯度在这里停住。"]
  p --> aux["6. balance = 4 * sum(f_i * P 的平均)。铺开时大约是 1，所有 token 选同一个专家时升向 4。"]
  f --> aux
  top --> run["7. y = 被选中的 P * expert(x)。这个 token 不跑另外三个专家。乘的是 P，不再归一化一次。"]
  run --> back["8. 变回 (B, T, 384)，加到残差上"]
  aux --> loss["训练器加上 moe_aux_weight 0.01 乘这 6 层该项的平均"]
```

`capacity_factor = 0` 时，每个被分配的 token 都跑。大于 0 时，每个专家最多跑 `max(1, ceil(factor * N * K / E))` 个 token，留下门概率最高的那些。这里有 `K`，是因为每个 token 要 `K` 个槽。`expert_counts` 是丢弃之前的分配。

`configs/b_moe.yaml` 把额外的旋钮留在默认值：路由器 `switch`，没有共享专家，每一层都路由，前馈宽度跟着 `ffn`。`configs/b_moe_flex.yaml` 是同样的深度和宽度，用上大规模混合专家的那些旋钮。第一层是单个 MLP（`n_dense_layers: 1`）。其余层在 8 个隐层宽 256 的 SwiGLU 专家里做 top-2，并加上一个每个 token 都以权重 1 去跑的共享专家。路由器丢掉的 token 仍留着这份共享输出。路由器本身是 `SwitchRouter`。以后的路由器替换这个模块，交回同样的选中概率、专家编号、均衡项和分配计数。

## 7. batch 和损失

```mermaid
flowchart LR
  corpus["字符编号，长度约 110 万"] --> window["1. 随机起点 i"]
  window --> x["2. x = 编号 i 到 i+T-1"]
  window --> y["2. y = 编号 i+1 到 i+T"]
  x --> model["GPT"]
  model --> logits["logits (B, T, 65)"]
  logits --> ce["交叉熵。不再移一次。位置 t 预测 y 的 t。"]
  y --> ce
```

损失把 `(B, T, 65)` 和目标展平，再对 `-log softmax(logits)[y]` 取平均。阶段 B 通过 `total_loss` 加上 `0.01 * balance`。

## 8. 生成

```mermaid
flowchart TB
  prompt["提示编号 (1, T)"] --> prefill["预填充：每一层写下 K 和 V。K 是旋转之后再存的。"]
  prefill --> last["1. 读最后一个位置的 logits (1, 65)"]
  last --> pick["2. 贪心 argmax，或者温度、再 top-k、再抽一个"]
  pick --> append["3. 把这个编号接上去。下一轮送的是它，不是整段提示。"]
  append --> step["一个新 query 对着缓存里的 key。n_seen 加 1。"]
  step --> last
```

关掉 `use_cache` 时，每一步都重算最后 `block_size` 个 token，也就是 nanoGPT 的做法。学习到的位置只存在于 `0 .. 255`。窗口满了之后，生成会重算末尾一段，而不是去要位置 256。

## 模块

| 路径 | 作用 |
|---|---|
| `envoy/model/moe.py` | Switch 路由器、专家、均衡损失。阶段 B。 |
| `envoy/model/blocks.py` | 归一化、RoPE、多头注意力、MLP、残差块。带编号的步骤。 |
| `envoy/model/gpt.py` | token embedding、一叠块、语言模型头、权重绑定。 |
| `envoy/model/cache.py` | 推理时的 K/V 记忆。 |
| `envoy/train/data.py` | 字符语料，以及向左移一个字符。 |
| `envoy/train/losses.py` | 交叉熵；模型如果交回均衡项，也加在这里。 |
| `envoy/train/loop.py` | AdamW、升温、余弦、梯度裁剪、检查点。 |
| `envoy/infer/engine.py` | 用缓存采样，或者像 nanoGPT 那样整段重算。 |
| `envoy/eval/profile.py` | 参数量，以及 `6N` 的 FLOP 估计。 |
| `configs/a_gpt.yaml` | 稠密基线。不要为了后面的阶段去改它。 |
| `configs/b_moe.yaml` | 和基线同样的宽度，MLP 换成四个 top-1 专家。 |
| `envoy/model/scales.py` | `--scale` 预设。教学规模沿用 YAML。`v4-flash`、`v4-pro`、`k3` 抄那篇论文的深度和隐层宽度。 |

## 从 nanoGPT 拿来的部分

训练 batch 是一个随机窗口，再加一份向左移一个字符的副本。损失函数不再移一次。矩阵初始化为 `N(0, 0.02)`。残差输出投影（`c_proj`）再乘 `1/sqrt(2 * n_layer)`。AdamW 只衰减维度不少于 2 的参数。学习率先线性升温，再按余弦下降。字符词表就是文件里出现过的符号。

nanoGPT 的模型始终用学习到的绝对位置、LayerNorm，以及线性层上的 bias。那套配方是 `configs/a_gpt_nanogpt.yaml`。默认块是 RMSNorm、RoPE、线性层没有 bias，因为 DeepSeek 是从这种块起步的。注意力写成分数、掩码、softmax、对 V 的混合，而不是一次 `scaled_dot_product_attention` 调用，这样读的时候能指出每一个张量。

## 教学尺寸和生产尺寸

第 4 步和第 5 步是一层的内部。每一层都走一遍，下一层拿到的是这一层的输出。教学图是 `configs/a_gpt.yaml`。生产图是同一个解码器，用 DeepSeek 的层数，以及我们和他们已经相同的块：RoPE、SwiGLU、pre-norm 的 RMSNorm、线性层没有 bias、因果掩码。用 `configs/a_gpt_swiglu.yaml --scale v4-pro` 来计数。`v4-flash` 和 `k3` 用这张图，层数另算。

### 教学

6 层，宽 384，6 个头，上下文 256，65 个字符。这是会真正去训练的尺寸。

```mermaid
flowchart TB
  t1["1. 文本变成编号。65 个字符。一个窗口是 (B, T)，T 最多 256。"]
  t2["2. 每个编号读一行。表是 (65, 384)。残差流 x 是 (B, T, 384)。"]
  t3["3. 走 6 层。第 1 层的输出是第 2 层的输入。层与层不共享权重。"]
  t4["4. 注意力。先 RMSNorm，再 Q、K、V。6 个头，每个 64 个数。RoPE 旋转 Q 和 K。未来的 key 被挡住。混合 V，再把结果加回 x。"]
  t5["5. 前馈。先 RMSNorm，然后 384 到 1536，GELU，回到 384。把结果加回 x。这条支路外面的旁路留着。"]
  t6["6. 最后一层之后，再来一次 RMSNorm 和绑定的头。logits 是 (B, T, 65)。位置 t 给下一个 token 打分。"]
  t7["7. 下一个 token 的损失同时更新 embedding 的行和各层。10,646,784 个参数。检查点把两者存在一起。"]
  t1 --> t2 --> t3 --> t4 --> t5 --> t6 --> t7
```

### 生产

同样的七步，在这个块已经能对齐的地方和 DeepSeek 对齐。深度和宽度来自 DeepSeek-V4-Pro：61 层，隐层 7168。位置编码是 RoPE，教学模型和 DeepSeek 用的是同一种旋转。激活是 SwiGLU，也就是 DeepSeek 的前馈。两条支路外面的块也是他们用的那种：支路之前做 RMSNorm，把支路加回没有归一化的残差流，线性层没有 bias，再加上因果掩码。头宽仍是 64，所以有 7168 / 64 = 112 个头。SwiGLU 的隐层宽是 19115，也就是最接近 `8 * 7168 / 3` 的整数。

```mermaid
flowchart TB
  p1["1. 文本变成编号。规模沿用 YAML 的词表。这里的计数用 65 个字符。T 最多 256。"]
  p2["2. 每个编号读一行。表是 (65, 7168)。残差流 x 是 (B, T, 7168)。"]
  p3["3. 走 61 层，也就是 DeepSeek-V4-Pro 的深度。v4-flash 走 43 层。k3 走 93 层。权重不共享。"]
  p4["4. 注意力。先 RMSNorm。112 个头，每个 64。RoPE 旋转 Q 和 K。未来的 key 被挡住。混合 V，再加回 x。线性层没有 bias。"]
  p5["5. 前馈。先 RMSNorm。SwiGLU：7168 到 19115，SiLU 门，回到 7168。把结果加回 x。"]
  p6["6. 最终 RMSNorm 和绑定的头。logits 是 (B, T, 65)。位置 t 给下一个 token 打分。"]
  p7["7. profile 算出 37,612,108,800 个参数。train 在分配这些参数之前停下来。"]
  p1 --> p2 --> p3 --> p4 --> p5 --> p6 --> p7
```

`v4-flash` 是这张图的 43 层、宽 4096：64 个头，SwiGLU 隐层 10923，8,657,842,176 个参数。`k3` 是把 61 层那张图延伸到 93 层，57,342,802,944 个参数。DeepSeek 的论文里还有压缩注意力、很多窄专家、填到 129,280 的不绑定词表，以及大约一百万 token 的上下文。`profile` 会把这些印出来，它们不是这张图里的步骤。

| 规模 | 层数 | 隐层宽度 | SwiGLU 稠密块，词表 65 | 论文总参数 |
|---|---:|---:|---:|---:|
| `teaching` | 6 | 384 | 10,646,784，那份配置仍是 GELU | |
| `v4-flash` | 43 | 4,096 | 8,657,842,176 | 2840 亿 |
| `v4-pro` | 61 | 7,168 | 37,612,108,800 | 1.6 万亿 |
| `k3` | 93 | 7,168 | 57,342,802,944 | 2.78 万亿 |

## 词表

这张路径连形状一起画在本文件开头。`data.tokenizer: char` 给文件里的每个字符一个编号。基线就是这个，65 行。`data.tokenizer: deepseek` 读取 `data/deepseek-v3/tokenizer.json`，也就是 DeepSeek-V3 公布的字节级 BPE。普通文本上 DeepSeek-V4 用的是同一套合并。`"ROMEO:"` 是四个编号，`[3674, 10259, 49, 28]`。`"你好"` 是一个编号，`30594`。embedding 仍是查一行，现在是 128,815 行、每行宽 384，语言模型头仍和这张表绑定。他们的 `config.json` 写的是 129,280，因为表被填到 128 的倍数。多出来的行不是 token，所以这个模型不分配它们。

## 后面的阶段可以动哪里

- 阶段 B 在 `envoy/model/moe.py`。它替换 `MLP`，并通过 `total_loss(..., aux=...)` 加上 `balance`。注意力保持稠密。对 `configs/a_gpt.yaml` 和 `configs/b_moe.yaml` 跑 `envoy profile`，用来检查存下来的参数变多、每个 token 的 FLOPs 几乎不变。
- 阶段 C 先让一组 query 头共享 K/V，再把它们压进更小的隐变量。切头在 `CausalSelfAttention.forward` 的第 3 步。
- 阶段 D 把 `self.blocks` 的中间一段绑成同一套权重并重复运行。起点是这个模型的检查点，不是随机初始化。

## 这一阶段已经做完的

- 测试覆盖了掩码、缓存与整段前向的一致性、对一个窗口的记忆，以及两步训练之后能重新加载。
- `envoy profile` 会写出 `runs/<name>/profile.json`。
- `configs/a_gpt_cpu.yaml` 在 CPU 上的 40 步冒烟记在 `notes/a_gpt.zh.md`。那是在检查整条链路，不是一个训练完的莎士比亚模型。想要后者，就训练基线配置。
