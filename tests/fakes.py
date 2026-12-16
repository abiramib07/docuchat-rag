"""Deterministic test doubles: no model downloads, no network."""

import hashlib
import re
from collections.abc import Iterator

import numpy as np

from app.llm import LLMResult

DIM = 64


class FakeEmbedder:
    """Bag-of-words hashed into a fixed-size vector.

    Texts that share words get high cosine similarity, which is enough to test
    retrieval logic end to end without a real model.
    """

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v


class FakeLLM:
    """Streams a canned answer and records what it was asked."""

    def __init__(self, answer: str = "The answer is 42 [1]."):
        self.answer = answer
        self.calls: list[dict] = []

    def stream_answer(self, system: str, messages: list[dict], result: LLMResult) -> Iterator[str]:
        self.calls.append({"system": system, "messages": messages})
        for word in self.answer.split(" "):
            yield word + " "
        result.input_tokens, result.output_tokens = 100, 20
