"""Dense GPT building blocks. Stage A lives here.

中文: 稠密 GPT 的零件。阶段 A 的模型代码在这里。
"""

from envoy.model.config import ModelConfig
from envoy.model.gpt import ForwardResult, GPT

__all__ = ["ForwardResult", "GPT", "ModelConfig"]
