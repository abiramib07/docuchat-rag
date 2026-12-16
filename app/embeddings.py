"""Text embeddings.

`Embedder` is the interface the rest of the app depends on; `FastEmbedEmbedder`
is the local ONNX implementation. Swapping to an API-based model means writing
one more class with the same two methods.
"""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """BAAI/bge-small-en-v1.5 via fastembed: 384-dim, runs on CPU, no API key."""

    def __init__(self, model_name: str):
        # Imported lazily so tests (which use a fake embedder) don't load ONNX
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models expect an instruction prefix on queries; query_embed adds it
        return _normalise(np.array(list(self._model.query_embed(text)), dtype=np.float32))[0]


def _normalise(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise so a dot product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)
