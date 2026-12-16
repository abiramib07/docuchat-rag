import pytest

from app.ingestion.chunker import chunk_pages, split_text
from app.ingestion.parsers import Page, ParseError, parse_file


def _paragraphs(n: int, words: int = 40) -> str:
    return "\n\n".join(" ".join(f"p{i}w{j}" for j in range(words)) + "." for i in range(n))


class TestSplitText:
    def test_short_text_is_single_chunk(self):
        assert split_text("Hello world.", 100, 10) == ["Hello world."]

    def test_chunks_respect_max_size(self):
        chunks = split_text(_paragraphs(20), chunk_size=300, overlap=50)
        assert len(chunks) > 1
        assert all(len(c) <= 300 for c in chunks)

    def test_consecutive_chunks_overlap(self):
        chunks = split_text(_paragraphs(30, words=8), chunk_size=300, overlap=60)
        assert len(chunks) > 2
        for prev, nxt in zip(chunks, chunks[1:]):
            # the first word of the next chunk appears near the end of the previous one
            assert nxt.split()[0] in prev[-120:]

    def test_no_text_is_lost(self):
        text = _paragraphs(10)
        chunks = split_text(text, chunk_size=250, overlap=0)
        assert "".join(chunks).replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")

    def test_unbreakable_token_is_hard_cut(self):
        chunks = split_text("x" * 250, chunk_size=100, overlap=0)
        assert [len(c) for c in chunks] == [100, 100, 50]


class TestChunkPages:
    def test_chunks_carry_page_numbers_and_never_span_pages(self):
        pages = [Page(1, "alpha " * 200), Page(2, "beta " * 200)]
        chunks = chunk_pages(pages, "doc1", "a.pdf", chunk_size=300, overlap=50)
        assert {c.page for c in chunks} == {1, 2}
        for c in chunks:
            expected = "alpha" if c.page == 1 else "beta"
            assert set(c.text.split()) == {expected}
        assert [c.index for c in chunks] == list(range(len(chunks)))
        assert chunks[0].id == "doc1:0"

    def test_overlap_must_be_smaller_than_size(self):
        with pytest.raises(ValueError):
            chunk_pages([Page(1, "abc")], "d", "f.txt", chunk_size=10, overlap=10)


class TestParsers:
    def test_text_file(self):
        pages = parse_file("notes.md", "# Title\n\nBody".encode())
        assert pages == [Page(1, "# Title\n\nBody")]

    def test_unsupported_type(self):
        with pytest.raises(ParseError):
            parse_file("image.png", b"\x89PNG")

    def test_empty_file_rejected(self):
        with pytest.raises(ParseError, match="No extractable text"):
            parse_file("empty.txt", b"   \n ")

    def test_corrupt_pdf_rejected(self):
        with pytest.raises(ParseError):
            parse_file("bad.pdf", b"not a pdf")

    def test_non_utf8_text_falls_back(self):
        pages = parse_file("legacy.txt", "café".encode("latin-1"))
        assert pages[0].text == "café"
