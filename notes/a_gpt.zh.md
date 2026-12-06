# 阶段 A 笔记

对照 `envoy/model/blocks.py` 和 `envoy/model/gpt.py` 里的编号步骤来读。

## 一个 token 的前向

`x` 是残差流，形状 `(B, T, C)`。

```
x = token_embedding[ids]
x = x + attention(norm(x))
x = x + mlp(norm(x))          # 这一行重复 N 层
logits = lm_head(norm(x))     # (B, T, vocab)
```

每个头的注意力：

```
scores = Q K^T / sqrt(head_dim)          # (B, H, T, T)
scores[未来] = -inf
weights = softmax(scores, dim=keys)
out = weights V
```

`head_dim = C / n_head`。这个缩放是为了不让点积随着 `head_dim` 变大，否则 softmax 会饱和。位置 `t` 的 token 只能读 key `0..t`，不能读更后面的。位置 `t` 的目标是下一个字符，这个错位在 `get_batch` 里完成，不在模型里。

RoPE 按位置旋转 Q 和 K，不旋转 V。默认块用 RoPE。`configs/a_gpt_nanogpt.yaml` 改为把一个学出来的位置向量加到 `x` 上，也就是 nanoGPT 的 `wpe`。

## 基线的参数是怎么加出来的

`configs/a_gpt.yaml` 在分词之后 `vocab = 65`。Embedding 和输出头绑定，所以语言模型头不是第二份拷贝。RoPE 没有位置表。RMSNorm 只有缩放，没有 bias。线性层没有 bias。

| 部分 | 数量 |
|---|---|
| 绑定的 token embedding | `65 * 384 = 24,960` |
| 一层：2 个 norm + QKV + 注意力输出 + MLP 升维 + MLP 降维 | `1,770,240` |
| 六层 | `10,621,440` |
| 最后的 norm | `384` |
| 合计 | `10,646,784` |

`envoy profile` 打出的总数一样。`active_parameters` 等于它，因为每个 token 都会用到全部权重。阶段 B 要让这一列相对“存下来的参数”变小。

每个 token 的训练 FLOPs，用的是 nanoGPT / PaLM 的估计：

```
6N + 12 * L * H * Q * T = 70,958,592
```

推理没有反向：

```
2N + 4 * L * H * Q * T = 23,652,864
```

没有学习到的位置表时，`N` 就是 `flops_n()`，即全部存下来的权重。

## 第一次实测

机器是这台 CPU。配置 `configs/a_gpt_cpu.yaml`（4 层，宽 128，上下文 128，795,904 个参数），40 次优化器更新，种子 1337。65 个字符上的均匀分布，损失是 `ln(65) ≈ 4.174`。还没训练的模型就在这个数上面一点。40 步只够看见损失在动，不够称为训练完成。

| 步 | 训练损失 | 验证损失 |
|---|---|---|
| 0 | 4.201 | 4.201 |
| 25 | 2.792 | 2.827 |
| 40 | 2.729 | 2.703 |

这个小模型、batch 16，一次前向加反向大约 0.038 秒（约 53,000 token/秒），不含 Adam。那 40 步的日志里，算上优化器大约是 35,000–50,000 token/秒。1060 万的基线这次没有训练。用 `configs/a_gpt.yaml` 训练之后，往这张表里加一行。

## 失败时通常是这里

- 掩码差了一位，token 看见了未来，损失下降是假的。`test_future_tokens_do_not_change_past_logits` 守着这件事。
- 数据加载器和损失函数都把目标错了一位。模型就会去预测后面第二个字符。
- 缓存里的 K 被旋转了第二次。缓存和整段前向的对比测试会失败。
- `n_seen` 在层循环里面累加，第 2 层用错了位置。
- 残差投影的标准差留在 0.02。方差会随深度变大。初始化会把每个 `c_proj` 缩小。
- 梯度累加时忘了把损失除掉。学习率就被乘了那么多倍。
