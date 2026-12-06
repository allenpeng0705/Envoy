# Envoy

Envoy is a small language model built one architectural idea at a time, so the code stays readable. Version 0.2 is stage B: the stage-A dense GPT, plus a Switch-style mixture of experts in place of the MLP. It is written in PyTorch from scratch. [nanoGPT](https://github.com/karpathy/nanoGPT) is the reference for the training loop, the character-level Shakespeare run, and the initialization, not a fork. The router follows Switch Transformers.

The numbered comments in the forward pass are the textbook. Read a step in English, the same step in 中文, then the line under it.

Envoy 是一个按一个结构想法往上长的小语言模型，代码要保持能读。0.2 版是阶段 B：阶段 A 的稠密 GPT，加上替换掉 MLP 的 Switch 混合专家。用 PyTorch 从零写。[nanoGPT](https://github.com/karpathy/nanoGPT) 是训练循环、字符级莎士比亚和初始化的参照，不是一份拷贝。路由器按 Switch Transformers。

前向里的编号注释就是教材。先读英文的一步，再读同一条中文，然后看下面那行代码。

## What is implemented / 现在有什么

Stage A is the dense GPT. Stage B replaces only its MLP with a router and experts. Latent attention and the loop block are still comments at the lines they will replace.

阶段 A 是稠密 GPT。阶段 B 只把它的 MLP 换成路由器和专家。潜变量注意力和循环块仍然只是注释，标在将来要替换的那一行。

| Stage | Status | Where to read |
|---|---|---|
| A dense GPT | kept as the baseline | `envoy/model/blocks.py`, `envoy/model/gpt.py` |
| B Switch MoE | this version | `envoy/model/moe.py` |
| C grouped-query, then latent attention | not started | step 3 of `CausalSelfAttention.forward` |
| D looped middle layers | not started | step 5 of `GPT.forward` |

## Install / 安装

Python 3.9+ and PyTorch 2.1+ are required. From the repository root:

需要 Python 3.9+ 和 PyTorch 2.1+。在仓库根目录：

```bash
pip install -e ".[dev]"
python -m pytest
python -m envoy profile --config configs/a_gpt.yaml
python -m envoy profile --config configs/b_moe.yaml
python -m envoy profile --config configs/a_gpt.yaml --scale v4-pro
python -m envoy profile --config configs/a_gpt.yaml --scale k3
python -m envoy train --config configs/a_gpt_cpu.yaml
python -m envoy train --config configs/b_moe_cpu.yaml
python -m envoy infer --checkpoint runs/a_gpt_cpu/ckpt.pt --prompt "ROMEO:"
```

`configs/a_gpt.yaml` is the dense baseline that later stages must keep (10,646,784 parameters, context 256). `configs/b_moe.yaml` is that same model with four top-1 experts (31,889,664 stored parameters, 10,656,000 active). `configs/b_moe_flex.yaml` keeps that depth and width and turns on a shared expert, a narrow SwiGLU width, top-2, and a dense first layer. The two CPU configs are the small versions of those. `configs/a_gpt_nanogpt.yaml` turns on nanoGPT's choices: LayerNorm, learned positions, biases, dropout 0.2.

`--scale teaching` is the default and leaves those files alone. `--scale v4-flash`, `--scale v4-pro`, and `--scale k3` copy the depth and hidden size from DeepSeek-V4-Flash (43 layers, width 4096), DeepSeek-V4-Pro (61 layers, width 7168), and Kimi K3 (93 layers, width 7168). `profile` prints the count for this block at that size. `train` still runs the teaching shape. The papers' compressed attention and fine-grained experts are recorded on the preset and are not built.

`configs/a_gpt.yaml` 是以后每个阶段都要留着的稠密基线（10,646,784 个参数，上下文 256）。`configs/b_moe.yaml` 是同一个模型加上四个 top-1 专家（存下 31,889,664 个参数，活跃 10,656,000 个）。`configs/b_moe_flex.yaml` 保持这个深度和宽度，并打开共享专家、窄的 SwiGLU 宽度、top-2，以及开头的稠密层。两份 CPU 配置是它们的小号版本。`configs/a_gpt_nanogpt.yaml` 打开 nanoGPT 的选择：LayerNorm、学习到的位置、bias、dropout 0.2。

`--scale teaching` 是默认，那些文件保持不动。`--scale v4-flash`、`--scale v4-pro`、`--scale k3` 分别抄 DeepSeek-V4-Flash（43 层，宽 4096）、DeepSeek-V4-Pro（61 层，宽 7168）和 Kimi K3（93 层，宽 7168）的深度和隐层宽度。`profile` 按这个块在那个尺寸上把参数加出来。`train` 仍跑教学尺寸。论文里的压缩注意力和细粒度专家记在预设上，不会被建出来。

The corpus `data/tinyshakespeare.txt` is already in the repo (1,115,394 characters, 65 symbols). `python -m envoy data` downloads it again. `configs/a_gpt_deepseek.yaml` is that same block with DeepSeek-V3's byte-level BPE (128,815 tokens, tied embedding, 60,086,784 parameters). `configs/a_gpt_swiglu.yaml` keeps the GELU baseline's size and replaces the feed-forward with SwiGLU at hidden width 1024. `python -m envoy data --tokenizer deepseek` downloads `data/deepseek-v3/tokenizer.json`.

语料 `data/tinyshakespeare.txt` 已经在仓库里（1,115,394 个字符，65 个符号）。`python -m envoy data` 会重新下载。`configs/a_gpt_deepseek.yaml` 是同一个块，换上 DeepSeek-V3 的字节级 BPE（128,815 个 token，绑定的 embedding，60,086,784 个参数）。`configs/a_gpt_swiglu.yaml` 保持 GELU 基线的参数量，把前馈换成隐层宽 1024 的 SwiGLU。`python -m envoy data --tokenizer deepseek` 下载 `data/deepseek-v3/tokenizer.json`。

## How to study one forward / 怎么把一次前向读完

Follow the step numbers. The same eight steps are drawn, with shapes, in [docs/design.en.md](docs/design.en.md) and [docs/design.zh.md](docs/design.zh.md). Shapes in the code are `(batch, time, channels)` unless a step says otherwise.

按编号往下读。同样的八步画在 [docs/design.en.md](docs/design.en.md) 和 [docs/design.zh.md](docs/design.zh.md) 里，图上带形状。代码里除了某一步另外说明，形状都是 `(batch, time, channels)`。

1. `GPT.forward` — token id to residual stream, N blocks, logits.
2. `Block.forward` — pre-norm residual, attention then the feed-forward.
3. `CausalSelfAttention.forward` — Q, K, V, heads, RoPE, cache.
4. `_attend` — scores, causal mask, softmax, mix of values.
5. `MLP.forward` — the dense channel mix. One expert is this module.
6. `envoy/model/moe.py` — router, top-k, balance loss, which expert runs.
7. `get_batch` then `token_cross_entropy` — why the target is already shifted.
8. `generate` — prefill, then one new token against the KV cache.

Stage A equations are in [notes/a_gpt.en.md](notes/a_gpt.en.md) and [notes/a_gpt.zh.md](notes/a_gpt.zh.md). Stage B is in [notes/b_moe.en.md](notes/b_moe.en.md) and [notes/b_moe.zh.md](notes/b_moe.zh.md). The product map is in [docs/design.en.md](docs/design.en.md) and [docs/design.zh.md](docs/design.zh.md).

阶段 A 的公式在 [notes/a_gpt.en.md](notes/a_gpt.en.md) 和 [notes/a_gpt.zh.md](notes/a_gpt.zh.md)。阶段 B 在 [notes/b_moe.en.md](notes/b_moe.en.md) 和 [notes/b_moe.zh.md](notes/b_moe.zh.md)。产品结构在 [docs/design.en.md](docs/design.en.md) 和 [docs/design.zh.md](docs/design.zh.md)。
