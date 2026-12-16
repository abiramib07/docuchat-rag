"""Hybrid retrieval: dense vectors + BM25 keywords, fused with Reciprocal Rank Fusion.

Why hybrid: embeddings capture meaning ("cost" ~ "price") but are weak on exact
tokens such as names, IDs or error codes; BM25 is the opposite. RRF combines the
two rankings using only rank positions, so no score normalisation or weight
tuning is needed.

The relevance gate uses the best *cosine similarity*: RRF scores are relative
(there's always a "best" result), but cosine tells us whether anything is
actually about the question.
"""

import re
import threading
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from app.embeddings import Embedder
from app.ingestion.chunker import Chunk
from app.store import VectorStore

RRF_K = 60  # standard constant from the RRF paper; dampens the impact of top ranks


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score, used for ordering
    similarity: float | None  # cosine similarity, if the chunk was a vector candidate


@dataclass
class RetrievalResult:
    hits: list[Hit] = field(default_factory=list)
    max_similarity: float = 0.0
    is_relevant: bool = False


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class HybridRetriever:
    def __init__(
        self, store: VectorStore, embedder: Embedder, top_k: int, candidate_k: int, min_relevance: float
    ):
        self._store = store
        self._embedder = embedder
        self._top_k = top_k
        self._candidate_k = candidate_k
        self._min_relevance = min_relevance
        self._bm25: BM25Okapi | None = None
        self._bm25_chunks: list[Chunk] = []
        self._bm25_version = -1
        self._lock = threading.Lock()

    def retrieve(self, query: str) -> RetrievalResult:
        if len(self._store) == 0:
            return RetrievalResult()

        vector_hits = self._store.search(self._embedder.embed_query(query), self._candidate_k)
        keyword_hits = self._keyword_search(query)

        similarity = {c.id: s for c, s in vector_hits}
        by_id = {c.id: c for c, _ in vector_hits} | {c.id: c for c in keyword_hits}
        fused = reciprocal_rank_fusion([[c.id for c, _ in vector_hits], [c.id for c in keyword_hits]])

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[: self._top_k]
        hits = [Hit(by_id[cid], score, similarity.get(cid)) for cid, score in ranked]

        max_sim = max(similarity.values(), default=0.0)
        return RetrievalResult(hits=hits, max_similarity=max_sim, is_relevant=max_sim >= self._min_relevance)

    def _keyword_search(self, query: str) -> list[Chunk]:
        tokens = tokenize(query)
        if not tokens:
            return []
        bm25, chunks = self._get_bm25()
        scores = bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [chunks[i] for i in order[: self._candidate_k] if scores[i] > 0]

    def _get_bm25(self) -> tuple[BM25Okapi, list[Chunk]]:
        """BM25 has no incremental update, so rebuild it whenever the store changes."""
        with self._lock:
            if self._bm25 is None or self._bm25_version != self._store.version:
                self._bm25_chunks = self._store.chunks
                self._bm25 = BM25Okapi([tokenize(c.text) for c in self._bm25_chunks])
                self._bm25_version = self._store.version
            return self._bm25, self._bm25_chunks
