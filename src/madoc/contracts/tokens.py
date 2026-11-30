"""Token counting contract.

Budget decisions (chunking, context selection) need a token count before any
model call. LM Studio's OpenAI-compatible server has no tokenize endpoint, so
the default is a deliberately CONSERVATIVE character heuristic (it over-counts
so we under-fill). If the team pins a model, swap in a counter backed by that
model's Hugging Face tokenizer; nothing else changes.
"""

from __future__ import annotations

import math
from typing import Protocol


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """ceil(len(text) / chars_per_token). 3.0 over-counts typical code
    tokenizers (~3.5-4 chars/token), which is the safe direction."""

    def __init__(self, chars_per_token: float = 3.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token)
