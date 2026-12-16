"""Turn an uploaded file into a list of pages of plain text.

Pages are kept separate so every chunk can carry a page number for citations.
Text files are treated as a single "page 1".
"""

import io
from dataclasses import dataclass

from pypdf import PdfReader


class ParseError(ValueError):
    """Raised when a file can't be turned into usable text."""


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str


def parse_file(filename: str, data: bytes) -> list[Page]:
    name = filename.lower()
    if name.endswith(".pdf"):
        pages = _parse_pdf(data)
    elif name.endswith((".txt", ".md")):
        pages = [Page(1, _decode_text(data))]
    else:
        raise ParseError(f"Unsupported file type: {filename}")

    pages = [p for p in pages if p.text.strip()]
    if not pages:
        # Most common cause: a scanned PDF with no text layer (OCR is out of scope)
        raise ParseError("No extractable text found (scanned PDFs are not supported yet).")
    return pages


def _parse_pdf(data: bytes) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(data))
        return [Page(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except Exception as exc:  # pypdf raises a variety of errors on malformed files
        raise ParseError(f"Could not read PDF: {exc}") from exc


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Fall back rather than reject: latin-1 never fails, worst case a few odd characters
        return data.decode("latin-1")
