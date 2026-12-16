"""Recursive text splitter.

Splits on the coarsest boundary that works (paragraph -> line -> sentence -> word),
then packs the pieces into chunks of at most `chunk_size` characters with
`overlap` characters carried over between neighbouring chunks.

Chunks never cross page boundaries, so every chunk maps to exactly one page.
"""

import re
from dataclasses import dataclass

from app.ingestion.parsers import Page

_SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    filename: str
    page: int
    index: int  # position of the chunk within its document
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc_id}:{self.index}"


def chunk_pages(
    pages: list[Page], doc_id: str, filename: str, chunk_size: int, overlap: int
) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for page in pages:
        for text in split_text(_normalise(page.text), chunk_size, overlap):
            chunks.append(Chunk(doc_id, filename, page.number, len(chunks), text))
    return chunks


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    pieces = _split_recursive(text, chunk_size, _SEPARATORS)
    return _merge(pieces, chunk_size, overlap)


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_recursive(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Break text into pieces no longer than chunk_size, preferring coarse boundaries."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    if not separators:
        # No natural boundary left (e.g. one huge token): hard cut
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        # Keep the separator attached so merged text reads naturally
        part = part + sep if i < len(parts) - 1 else part
        if len(part) <= chunk_size:
            if part.strip():
                pieces.append(part)
        else:
            pieces.extend(_split_recursive(part, chunk_size, rest))
    return pieces


def _merge(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack pieces into chunks; start each new chunk with the tail of the previous one.

    Overlap is best-effort: if the next piece is so large that tail + piece would exceed
    chunk_size, the overlap is dropped and the chunk starts on a clean boundary instead.
    """
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            tail = _overlap_tail(current, overlap)
            current = tail if len(tail) + len(piece) <= chunk_size else ""
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _overlap_tail(text: str, overlap: int) -> str:
    """Last ~`overlap` characters, starting at a word boundary."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail
