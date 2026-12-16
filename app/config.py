"""Application settings, loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM: which provider answers questions. All sit behind the same LLM interface.
    llm_provider: Literal["gemini", "mistral", "claude"] = "gemini"
    llm_max_tokens: int = 4096

    # Gemini (default). Flash-Lite with low thinking: ~1 s to first token in testing,
    # whereas full Flash spent 30+ s on hidden reasoning before answering.
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_thinking_level: str = "low"
    # Tried (comma-separated) when the main model is overloaded; measured ~1.4 s to first token.
    gemini_fallback_models: str = "gemini-3.1-flash-lite"

    # Mistral. mistral-small is open-weight (Apache 2.0); mistral-medium is stronger.
    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-latest"

    # Claude (alternative)
    anthropic_api_key: str = ""
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "low"  # Q&A over short context doesn't need deep reasoning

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
