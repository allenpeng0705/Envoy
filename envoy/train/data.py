"""Load a text file and cut it into the (input, next-character) batches nanoGPT uses.

The model does not shift. ``x[t]`` is the character the network reads at
position ``t``, and ``y[t]`` is the character it must predict there, which is
``x[t + 1]`` in the original file.

中文: 读取文本，切成 nanoGPT 那种 (输入, 下一个字符) 的 batch。

模型自己不错位。``x[t]`` 是网络在位置 ``t`` 读到的字符，``y[t]`` 是它在那里
必须预测的字符，也就是原文件里的 ``x[t + 1]``。
"""

from __future__ import annotations

from pathlib import Path

import torch


def load_text(path: str | Path) -> str:
    file = Path(path)
    if not file.is_file():
        hint = ""
        if file.name == "tinyshakespeare.txt":
            hint = " Run `python -m envoy data` to download it."
        raise FileNotFoundError(f"training text not found: {file}.{hint}")
    return file.read_text(encoding="utf-8")


def split_tokens(ids: list[int], train_frac: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous split, matching nanoGPT: the first fraction trains, the tail validates.

    Fitting the character vocabulary on the whole file, then cutting, is the
    shakespeare_char setup. The DeepSeek tokenizer is not fit on this file:
    its merges are the published ones, and this function only cuts the ids.

    中文: 连续切分，和 nanoGPT 一样：前面一段训练，尾巴做验证。

    先用整份文件拟合字符词表再切开，这是 shakespeare_char 的做法。
    DeepSeek 的分词器不在这份文件上拟合：合并规则是公布的那一套，这里只切开编号。
    """
    if not ids:
        raise ValueError("no tokens to split")
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be between 0 and 1")
    cut = int(len(ids) * train_frac)
    cut = min(max(cut, 1), len(ids) - 1)
    train = torch.tensor(ids[:cut], dtype=torch.long)
    val = torch.tensor(ids[cut:], dtype=torch.long)
    return train, val


def require_split(name: str, data: torch.Tensor, block_size: int) -> None:
    need = block_size + 1
    if len(data) < need:
        raise ValueError(
            f"{name} split has {len(data)} tokens; need at least {need} "
            f"so a window of {block_size} has a next-character target. "
            "Use a longer file (`python -m envoy data`) or a smaller block_size."
        )


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows. ``y`` is ``x`` shifted one character to the left, same length.

    中文: 随机窗口。``y`` 是 ``x`` 向左移一个字符，长度相同。
    """
    require_split("batch", data, block_size)

    # Step 1. Pick a random start in the token stream. The highest legal start
    # is len - block_size - 1, so the target window still has one character
    # past the input window. randint's upper bound is exclusive, hence
    # high = len - block_size.
    # 第 1 步. 在 token 流里随机选一个起点。最大的合法起点是 len - block_size - 1，
    # 这样目标窗口还比输入窗口多出一个字符。randint 的上界是开区间，所以 high = len - block_size。
    starts = torch.randint(0, len(data) - block_size, (batch_size,))

    # Step 2. x is the characters the model reads. y is those characters shifted
    # one to the left: y[t] is the character that follows x[t]. Same length.
    # The model predicts y[t] from x[0]..x[t] and must not shift again.
    # 第 2 步. x 是模型读到的字符。y 是这些字符向左移一位：y[t] 是紧跟在 x[t] 后面的字符。
    # 两者一样长。模型用 x[0]..x[t] 预测 y[t]，不能再移一次。
    x = torch.stack([data[int(i) : int(i) + block_size] for i in starts])
    y = torch.stack([data[int(i) + 1 : int(i) + 1 + block_size] for i in starts])

    # Step 3. Move the batch to the device the model lives on. The full corpus
    # stays on CPU; only this window is copied.
    # 第 3 步. 把这个 batch 搬到模型所在的设备。整份语料留在 CPU，只拷贝这个窗口。
    return x.to(device), y.to(device)
