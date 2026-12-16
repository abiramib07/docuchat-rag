"""The RAG service: ingest documents and answer questions about them.

This is the only module that knows the whole pipeline. Its collaborators
(store, embedder, retriever, LLM) are injected, which is what lets the tests
run the full flow with fakes.
"""

import hashlib
import logging
import re
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from app.config import Settings
from app.embeddings import Embedder
from app.ingestion.chunker import chunk_pages
from app.ingestion.parsers import parse_file
from app.llm import LLM, LLMError, LLMResult
from app.models import DocumentInfo, HistoryMessage, UploadResult
from app.prompts import (
    NO_CONTEXT_ANSWER,
    NO_DOCUMENTS_ANSWER,
    SYSTEM_PROMPT,
    build_messages,
    clean_citations,
    retrieval_query,
)
from app.retrieval import HybridRetriever, RetrievalResult
from app.store import VectorStore

logger = logging.getLogger(__name__)


class RagService:
    def __init__(self, settings: Settings, store: VectorStore, embedder: Embedder, llm: LLM):
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._llm = llm
        self._retriever = HybridRetriever(
            store,
            embedder,
            top_k=settings.top_k,
            candidate_k=settings.candidate_k,
            min_relevance=settings.min_relevance,
        )
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        # Ingestion is CPU-bound (embedding), so running uploads in parallel gains nothing,
        # and serialising them makes the "already indexed?" check race-free: two uploads of
        # the same file can't both pass it and index the document twice.
        self._ingest_lock = threading.Lock()

    # ---- documents ---------------------------------------------------------

    def list_documents(self) -> list[DocumentInfo]:
        return [DocumentInfo(**d) for d in self._store.documents()]

    def ingest(self, filename: str, data: bytes) -> UploadResult:
        with self._ingest_lock:
            return self._ingest(filename, data)

    def _ingest(self, filename: str, data: bytes) -> UploadResult:
        filename = _safe_filename(filename)
        doc_id = hashlib.sha256(data).hexdigest()[:16]

        if self._store.has_document(doc_id):
            return UploadResult(document=self._get_document(doc_id), already_indexed=True)

        t0 = time.perf_counter()
        pages = parse_file(filename, data)
        chunks = chunk_pages(
            pages, doc_id, filename, self._settings.chunk_size, self._settings.chunk_overlap
        )
        vectors = self._embedder.embed_documents([c.text for c in chunks])
        self._store.add(chunks, vectors)

        # Keep the original so it can be re-indexed later (e.g. with a new chunker/model)
        doc_dir = self._settings.uploads_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / filename).write_bytes(data)

        logger.info(
            "document ingested",
            extra={"fields": {
                "event": "ingest", "doc_id": doc_id, "doc_name": filename, "pages": len(pages),
                "chunks": len(chunks), "ms": round((time.perf_counter() - t0) * 1000),
            }},
        )
        return UploadResult(document=self._get_document(doc_id), already_indexed=False)

    def delete_document(self, doc_id: str) -> bool:
        deleted = self._store.delete_document(doc_id)
        doc_dir = self._settings.uploads_dir / doc_id
        # doc_id comes from the URL: only touch a direct child of uploads_dir
        if doc_dir.parent == self._settings.uploads_dir and doc_dir.is_dir():
            shutil.rmtree(doc_dir)
        return deleted

    def _get_document(self, doc_id: str) -> DocumentInfo:
        return next(d for d in self.list_documents() if d.doc_id == doc_id)

    # ---- chat --------------------------------------------------------------

    def answer(self, question: str, history: list[HistoryMessage], request_id: str = "-") -> Iterator[dict]:
        """Yield events for one chat turn: sources -> token* -> done (or error)."""
        t_start = time.perf_counter()
        log = {"event": "chat", "request_id": request_id, "question_chars": len(question)}

        if len(self._store) == 0:
            yield from self._canned(NO_DOCUMENTS_ANSWER, log, t_start, "no_documents")
            return

        turns = self._trim_history(history)

        t0 = time.perf_counter()
        retrieval = self._retriever.retrieve(retrieval_query(question, turns))
        log["retrieve_ms"] = _ms(t0)
        log["max_similarity"] = round(retrieval.max_similarity, 3)
        log["retrieved"] = [
            {"id": h.chunk.id, "sim": None if h.similarity is None else round(h.similarity, 3)}
            for h in retrieval.hits
        ]

        if not retrieval.is_relevant:
            # Nothing relevant: answering anyway would invite hallucination, and costs a model call.
            # The weak matches are not shown to the user (they'd contradict "not found") but are logged.
            yield {"type": "sources", "sources": []}
            yield from self._canned(NO_CONTEXT_ANSWER, log, t_start, "below_relevance_threshold")
            return

        yield {"type": "sources", "sources": _sources_payload(retrieval)}

        messages = build_messages(question, retrieval.hits, turns)
        result = LLMResult()
        parts: list[str] = []
        t0 = time.perf_counter()
        try:
            for text in self._llm.stream_answer(SYSTEM_PROMPT, messages, result):
                if not parts:
                    log["llm_first_token_ms"] = _ms(t0)
                parts.append(text)
                yield {"type": "token", "text": text}
        except LLMError as exc:
            log.update(outcome="llm_error", error=str(exc), total_ms=_ms(t_start))
            logger.warning("chat failed", exc_info=exc, extra={"fields": log})
            yield {"type": "error", "message": str(exc)}
            return

        log["llm_ms"] = _ms(t0)
        answer, cited, invalid = clean_citations("".join(parts), len(retrieval.hits))

        if result.stop_reason == "refusal":
            answer, cited, outcome = "I can't help with that request.", [], "refusal"
        elif result.stop_reason == "max_tokens":
            answer, outcome = answer + "\n\n_(Answer truncated.)_", "truncated"
        else:
            outcome = "answered"

        log.update(
            outcome=outcome, cited=cited, invalid_citations=invalid, stop_reason=result.stop_reason,
            model=result.model, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            total_ms=_ms(t_start),
        )
        logger.info("chat answered", extra={"fields": log})
        yield {"type": "done", "answer": answer, "cited": cited, "grounded": True}

    def _trim_history(self, history: list[HistoryMessage]) -> list[dict]:
        """Keep only the last N exchanges so the prompt size stays bounded."""
        turns = [m.model_dump() for m in history[-2 * self._settings.history_turns :]]
        while turns and turns[0]["role"] != "user":  # the API requires a user turn first
            turns.pop(0)
        if turns and turns[-1]["role"] == "user":  # an unanswered question; the new one replaces it
            turns.pop()
        return turns

    @staticmethod
    def _canned(answer: str, log: dict, t_start: float, outcome: str) -> Iterator[dict]:
        log.update(outcome=outcome, total_ms=_ms(t_start))
        logger.info("chat answered", extra={"fields": log})
        yield {"type": "token", "text": answer}
        yield {"type": "done", "answer": answer, "cited": [], "grounded": False}


def _sources_payload(retrieval: RetrievalResult) -> list[dict]:
    return [
        {
            "id": i,
            "doc_id": h.chunk.doc_id,
            "filename": h.chunk.filename,
            "page": h.chunk.page,
            "text": h.chunk.text,
            "similarity": None if h.similarity is None else round(h.similarity, 3),
        }
        for i, h in enumerate(retrieval.hits, start=1)
    ]


def _safe_filename(name: str) -> str:
    """Strip any path and unusual characters from a client-supplied filename."""
    name = Path(name.replace("\\", "/")).name
    name = re.sub(r"[^\w.\- ]", "_", name).strip(" .")
    return name[:150] or "document"


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)
