"""HTTP layer: routes, validation, SSE streaming and static frontend.

Run with:  uvicorn app.main:create_app --factory --reload
(--factory means importing this module, e.g. in tests, doesn't load the embedding model.)
"""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.embeddings import Embedder, FastEmbedEmbedder
from app.ingestion.parsers import ParseError
from app.llm import LLM, ClaudeLLM
from app.logging_setup import RequestIdMiddleware, configure_logging, request_id_var
from app.models import ChatRequest, DocumentInfo, UploadResult
from app.rag import RagService
from app.store import VectorStore

STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None, embedder: Embedder | None = None, llm: LLM | None = None
) -> FastAPI:
    """App factory. Tests pass fakes for the embedder and LLM; production builds the real ones."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    if embedder is None:
        logger.info("loading embedding model", extra={"fields": {"model": settings.embedding_model}})
        embedder = FastEmbedEmbedder(settings.embedding_model)
    if llm is None:
        llm = ClaudeLLM(
            settings.anthropic_api_key, settings.llm_model, settings.llm_effort, settings.llm_max_tokens
        )

    store = VectorStore(path=settings.qdrant_path, url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    rag = RagService(settings, store, embedder, llm)

    app = FastAPI(title="DocuChat", version="1.0.0")
    app.add_middleware(RequestIdMiddleware)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "documents": len(rag.list_documents())}

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents():
        return rag.list_documents()

    # Plain `def` (not async): parsing + embedding are CPU-bound, so FastAPI runs this in a worker thread.
    @app.post("/api/documents", response_model=UploadResult, status_code=201)
    def upload_document(file: UploadFile):
        name = file.filename or ""
        if not name.lower().endswith(settings.allowed_extensions):
            raise HTTPException(415, f"Only {', '.join(settings.allowed_extensions)} files are supported.")

        max_bytes = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        if not data:
            raise HTTPException(400, "File is empty.")

        try:
            return rag.ingest(name, data)
        except ParseError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str):
        if not rag.delete_document(doc_id):
            raise HTTPException(404, "Document not found.")

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
        if len(body.question) > settings.max_question_chars:
            raise HTTPException(422, f"Question is longer than {settings.max_question_chars} characters.")

        request_id = request_id_var.get()
        events = rag.answer(body.question, body.history, request_id=request_id)
        return StreamingResponse(
            _sse(events, request_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


def _sse(events: Iterator[dict], request_id: str) -> Iterator[str]:
    """Serialise events as Server-Sent Events. Unexpected errors become an error event,
    because once streaming has started we can no longer change the HTTP status."""
    try:
        for event in events:
            yield f"data: {json.dumps(event)}\n\n"
    except Exception:
        logger.exception("unexpected error during chat", extra={"fields": {"request_id": request_id}})
        yield f"data: {json.dumps({'type': 'error', 'message': 'Something went wrong. Please try again.'})}\n\n"
