"""Application settings, loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    anthropic_api_key: str = ""
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "low"  # Q&A over short context doesn't need deep reasoning
    llm_max_tokens: int = 4096

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Storage
    data_dir: Path = Path("./data")
    # Vector DB: empty QDRANT_URL = embedded Qdrant persisted under data_dir/qdrant.
    # Set it (e.g. http://qdrant:6333 or a Qdrant Cloud URL) to use a Qdrant server.
    qdrant_url: str = ""
    qdrant_api_key: str = ""

    # Ingestion
    chunk_size: int = 1000
    chunk_overlap: int = 150
    max_upload_mb: int = 20
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt", ".md")

    # Retrieval
    top_k: int = 5
    candidate_k: int = 20
    # Cosine similarity below which we answer "not found" without calling the LLM.
    # Model-specific: bge scores are compressed (unrelated text still scores ~0.4-0.5).
    # 0.55 was chosen from eval/run_eval.py: off-topic max 0.52, answerable min 0.58.
    min_relevance: float = 0.55

    # Chat
    max_question_chars: int = 2000
    history_turns: int = 3

    log_level: str = "INFO"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"


@lru_cache
def get_settings() -> Settings:
    return Settings()
