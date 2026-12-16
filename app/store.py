"""Vector store backed by Qdrant.

Two modes, same code:
  - local (default): Qdrant runs embedded in this process and persists to a folder.
    No server, no Docker; ideal for development and a single-instance deployment.
  - server: set QDRANT_URL (and QDRANT_API_KEY) to use a Qdrant server or Qdrant
    Cloud. This is the production path: HNSW indexing, replication, horizontal scale.

Chunk text and metadata are stored as the point payload. A copy of all chunks is
also kept in memory because BM25 keyword search needs the full corpus; at larger
scale that would move to Qdrant sparse vectors or Postgres full-text search.
"""

import threading
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from app.ingestion.chunker import Chunk

COLLECTION = "chunks"
_ID_NAMESPACE = uuid.UUID("6f1c1b8e-6d0f-4a43-9d8a-0b6c2f8e5a11")


class VectorStore:
    def __init__(self, path: Path | None = None, url: str | None = None, api_key: str | None = None):
        self._is_server = bool(url)
        if url:
            self._client = QdrantClient(url=url, api_key=api_key or None)
        else:
            if path is None:
                raise ValueError("either a local path or a server url is required")
            path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(path))
        self._lock = threading.Lock()
        self.version = 0  # bumped on every change so dependent indexes (BM25) know to rebuild
        self._chunks: list[Chunk] = self._load_all_chunks()

    # ---- reads -------------------------------------------------------------

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    def has_document(self, doc_id: str) -> bool:
        return any(c.doc_id == doc_id for c in self._chunks)

    def documents(self) -> list[dict]:
        """One entry per document: id, filename, number of chunks and pages."""
        docs: dict[str, dict] = {}
        for c in self._chunks:
            d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "filename": c.filename, "chunks": 0, "pages": set()})
            d["chunks"] += 1
            d["pages"].add(c.page)
        return [{**d, "pages": len(d["pages"])} for d in docs.values()]

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Top-k chunks by cosine similarity."""
        if not self._chunks:
            return []
        response = self._client.query_points(
            COLLECTION, query=query_vector.tolist(), limit=k, with_payload=True
        )
        return [(_to_chunk(p.payload), float(p.score)) for p in response.points]

    # ---- writes ------------------------------------------------------------

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        with self._lock:
            self._ensure_collection(dim=vectors.shape[1])
            self._client.upsert(
                COLLECTION,
                points=[
                    models.PointStruct(id=_point_id(c), vector=v.tolist(), payload=_to_payload(c))
                    for c, v in zip(chunks, vectors)
                ],
                wait=True,
            )
            # Upsert overwrites points with the same id, so mirror that in memory:
            # re-adding a chunk must replace it, not duplicate it.
            new_ids = {c.id for c in chunks}
            self._chunks = [c for c in self._chunks if c.id not in new_ids] + chunks
            self.version += 1

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if not self.has_document(doc_id):
                return False
            self._client.delete(
                COLLECTION,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
                    )
                ),
                wait=True,
            )
            self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
            self.version += 1
            return True

    def close(self) -> None:
        self._client.close()

    # ---- internals ---------------------------------------------------------

    def _ensure_collection(self, dim: int) -> None:
        if self._client.collection_exists(COLLECTION):
            return
        self._client.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
        )
        if self._is_server:
            # Index the field used to delete a document's chunks (local mode ignores payload indexes)
            self._client.create_payload_index(COLLECTION, "doc_id", models.PayloadSchemaType.KEYWORD)

    def _load_all_chunks(self) -> list[Chunk]:
        if not self._client.collection_exists(COLLECTION):
            return []
        chunks, offset = [], None
        while True:
            points, offset = self._client.scroll(COLLECTION, limit=1000, offset=offset, with_payload=True)
            chunks.extend(_to_chunk(p.payload) for p in points)
            if offset is None:
                break
        return sorted(chunks, key=lambda c: (c.doc_id, c.index))


def _point_id(chunk: Chunk) -> str:
    # Qdrant ids must be ints or UUIDs; derive a stable UUID from "doc_id:index"
    return str(uuid.uuid5(_ID_NAMESPACE, chunk.id))


def _to_payload(c: Chunk) -> dict:
    return {"doc_id": c.doc_id, "filename": c.filename, "page": c.page, "index": c.index, "text": c.text}


def _to_chunk(payload: dict) -> Chunk:
    return Chunk(payload["doc_id"], payload["filename"], payload["page"], payload["index"], payload["text"])
