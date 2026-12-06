"""Character tokenizer. One character is one token, so the embedding rows stay visible.

English: nanoGPT's shakespeare_char dataset does the same thing. A BPE tokenizer
is a later swap behind ``encode`` / ``decode``; the model never sees strings.

中文: nanoGPT 的 shakespeare_char 数据集也是这样。BPE 是以后的替换，
仍然走 ``encode`` / ``decode``。模型看不到字符串。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class CharTokenizer:
    chars: list[str]

    def __post_init__(self) -> None:
        if not self.chars:
            raise ValueError("tokenizer vocabulary is empty")
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.last_skipped = 0

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @classmethod
    def fit(cls, text: str) -> CharTokenizer:
        """Build a closed vocabulary from ``text``. Order is sorted, so it is stable.

        中文: 用 ``text`` 建一个封闭词表。按字符排序，所以同样的文本得到同样的编号。
        """
        if not text:
            raise ValueError("cannot fit a tokenizer on empty text")
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        """Encode ``text``. Characters outside the vocabulary are skipped, not invented.

        The training corpus defines the alphabet. A prompt character the model
        has never seen has no row. ``last_skipped`` records how many were dropped.

        中文: 编码 ``text``。词表以外的字符被跳过，不会临时编一个号。

        训练语料决定字母表。模型没见过的字符没有对应的一行。
        ``last_skipped`` 记下丢掉了几个。
        """
        ids: list[int] = []
        skipped = 0
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                skipped += 1
                continue
            ids.append(idx)
        self.last_skipped = skipped
        return ids

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self) -> dict:
        return {"type": "char", "chars": list(self.chars)}

    @classmethod
    def from_dict(cls, payload: dict) -> CharTokenizer:
        return cls(list(payload["chars"]))


# DeepSeek-V3 config.json pads the embedding to 129280 so the row count is a
# multiple of 128. Those extra rows are not tokens. The file's vocabulary is
# the real table, and token ids index it directly.
# DeepSeek-V3 的 config.json 把 embedding 填到 129280，好让行数是 128 的倍数。
# 多出来的行不是 token。文件里的词表才是真正的表，token 编号直接拿去查行。
DEEPSEEK_PADDED_VOCAB = 129280
DEEPSEEK_TOKENIZER_PATH = "data/deepseek-v3/tokenizer.json"


class DeepSeekTokenizer:
    """DeepSeek-V3's published byte-level BPE. The merges are not retrained here.

    ``tokenizer.json`` is the file from ``deepseek-ai/DeepSeek-V3``. The same
    merges are what DeepSeek-V4 uses for ordinary text. Encoding a string
    returns their token ids. Byte-level BPE can represent any string, so
    nothing is skipped.

    中文: DeepSeek-V3 公布的字节级 BPE。这里不重新训练合并规则。

    ``tokenizer.json`` 来自 ``deepseek-ai/DeepSeek-V3``。普通文本上，
    DeepSeek-V4 用的是同一套合并。编码一个字符串得到的就是他们的 token 编号。
    字节级 BPE 能表示任何字符串，所以不会丢字。
    """

    def __init__(self, inner, path: str):
        self._inner = inner
        self.path = path
        self.last_skipped = 0
        self._vocab_size = int(inner.get_vocab_size(with_added_tokens=True))

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @classmethod
    def load(cls, path: str) -> DeepSeekTokenizer:
        file = Path(path)
        if not file.is_file():
            raise FileNotFoundError(
                f"DeepSeek tokenizer not found: {file}. "
                "Run `python -m envoy data --tokenizer deepseek`."
            )
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "DeepSeek's vocabulary is loaded with the `tokenizers` package. "
                "Install it with `pip install tokenizers`."
            ) from exc
        # Step 1. Load their published vocab and merges. This does not look at
        # our corpus and does not add a merge.
        # 第 1 步. 读入他们公布的词表和合并规则。不看我们的语料，也不新加一条合并。
        return cls(Tokenizer.from_file(str(file)), str(file))

    def encode(self, text: str) -> list[int]:
        # Step 2. Their pretokenizer and merges cut the string into ids.
        # No begin-of-sentence token is inserted. The trainer still sees a
        # plain stream, the same shape the character tokenizer produced.
        # 第 2 步. 他们的预切分和合并把字符串切成编号。
        # 不插入句首特殊 token。训练器看到的仍是一条普通的编号流，
        # 形状和字符分词器交出来的一样。
        self.last_skipped = 0
        return list(self._inner.encode(text).ids)

    def decode(self, ids) -> str:
        # Step 3. Join the token pieces back into text. Ids are their ids.
        # 第 3 步. 把 token 拼回文本。编号就是他们的编号。
        return self._inner.decode([int(i) for i in ids])

    def to_dict(self) -> dict:
        return {"type": "deepseek", "path": self.path, "vocab_size": self.vocab_size}

    @classmethod
    def from_dict(cls, payload: dict) -> DeepSeekTokenizer:
        return cls.load(str(payload.get("path", DEEPSEEK_TOKENIZER_PATH)))


def load_tokenizer(kind: str, text: str, path: str = DEEPSEEK_TOKENIZER_PATH):
    """Build the tokenizer named by the config. ``char`` is fit on ``text``.

    中文: 按配置的名字建分词器。``char`` 在 ``text`` 上拟合。
    """
    if kind == "char":
        return CharTokenizer.fit(text)
    if kind == "deepseek":
        return DeepSeekTokenizer.load(path)
    raise ValueError("tokenizer must be 'char' or 'deepseek'")


def tokenizer_from_dict(payload: dict):
    """Rebuild whichever tokenizer a checkpoint stored.

    A stage-A checkpoint has no ``type`` key. Those are character tokenizers.

    中文: 按检查点里存的内容重建分词器。

    阶段 A 的检查点没有 ``type``。那些是字符分词器。
    """
    if payload.get("type") == "deepseek":
        return DeepSeekTokenizer.from_dict(payload)
    return CharTokenizer.from_dict(payload)
