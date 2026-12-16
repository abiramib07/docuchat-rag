"""Shared helpers for the evaluation scripts: load a dataset, index its documents,
and decide whether a retrieved chunk is the "right" one."""

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.embeddings import FastEmbedEmbedder
from app.ingestion.chunker import Chunk, chunk_pages
from app.ingestion.parsers import parse_file
from app.store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "eval" / "datasets"


@dataclass
class Dataset:
    name: str
    doc_paths: list[Path]
    answerable: list[dict]
    unanswerable: list[str]
    near_miss: list[str] = field(default_factory=list)


def load_dataset(name_or_path: str, docs_dir: str | None) -> Dataset:
    """Datasets live in eval/datasets/<name>.json. Documents come from --docs-dir, else
    the dataset's own docs_dir (relative to the repo root)."""
    path = Path(name_or_path)
    if not path.is_file():
        path = DATASETS / f"{name_or_path}.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    folder = Path(docs_dir) if docs_dir else ROOT / data.get("docs_dir", "sample_docs")
    if data.get("docs"):
        doc_paths = [folder / name for name in data["docs"]]
    else:
        doc_paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".pdf", ".txt", ".md"})
    missing = [str(p) for p in doc_paths if not p.exists()]
    if missing:
        raise SystemExit(f"Documents not found: {missing}. Pass --docs-dir pointing at the folder that holds them.")

    return Dataset(
        name=data.get("name", path.stem),
        doc_paths=doc_paths,
        answerable=data["answerable"],
        unanswerable=data.get("unanswerable", []),
        near_miss=data.get("near_miss", []),
    )


def build_index(dataset: Dataset, settings: Settings) -> tuple[VectorStore, FastEmbedEmbedder, tempfile.TemporaryDirectory]:
    """Index the dataset's documents into a throwaway embedded Qdrant. Caller closes the store
    and cleans up the temp dir."""
    embedder = FastEmbedEmbedder(settings.embedding_model)
    tmp = tempfile.TemporaryDirectory()
    store = VectorStore(Path(tmp.name))
    for path in dataset.doc_paths:
        doc_id = re.sub(r"\W+", "_", path.stem)
        chunks = chunk_pages(
            parse_file(path.name, path.read_bytes()), doc_id, path.name, settings.chunk_size, settings.chunk_overlap
        )
        store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return store, embedder, tmp


def normalise(text: str) -> str:
    """PDF text has irregular line breaks and spacing; compare on collapsed whitespace."""
    return " ".join(text.lower().split())


def is_match(chunk: Chunk, case: dict) -> bool:
    """A chunk is relevant if it contains the case's gold phrase (and comes from the right file,
    when the dataset says which)."""
    if case.get("file") and chunk.filename != case["file"]:
        return False
    return normalise(case["expect"]) in normalise(chunk.text)


def rank_of_first_match(chunks: list[Chunk], case: dict) -> int | None:
    return next((i + 1 for i, c in enumerate(chunks) if is_match(c, case)), None)


def check_labels(dataset: Dataset, store: VectorStore) -> list[str]:
    """Label sanity check: every gold phrase must exist in at least one chunk, otherwise the
    question can never be scored as a hit and the metric would be wrong, not the system."""
    chunks = store.chunks
    return [c["id"] for c in dataset.answerable if not any(is_match(ch, c) for ch in chunks)]
