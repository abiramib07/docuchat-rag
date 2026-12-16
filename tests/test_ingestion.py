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


class TestContextualHeaders:
    def test_chunk_continuing_a_section_gets_its_heading(self):
        body = " ".join(f"Limitation number {i} is described here in detail." for i in range(40))
        pages = [Page(1, f"Limitations of Kerberos,\n\n{body}")]
        chunks = chunk_pages(pages, "d", "k.pdf", chunk_size=300, overlap=50)
        assert len(chunks) > 2
        assert chunks[0].text.startswith("Limitations of Kerberos")  # heading already there: no prefix
        assert all(c.text.startswith("[Limitations of Kerberos]") for c in chunks[1:])

    def test_heading_carries_across_pages_and_updates(self):
        pages = [Page(1, "2. Data Encryption Standard\n\n" + "DES text. " * 60), Page(2, "More DES details. " * 5)]
        chunks = chunk_pages(pages, "d", "c.pdf", chunk_size=300, overlap=0)
        assert chunks[-1].page == 2 and chunks[-1].text.startswith("[2. Data Encryption Standard]")

    def test_markdown_headings_are_detected(self):
        pages = [Page(1, "## Annual leave\n\n" + "Leave rules apply. " * 40)]
        chunks = chunk_pages(pages, "d", "h.md", chunk_size=300, overlap=0)
        assert chunks[1].text.startswith("[Annual leave]")

    @pytest.mark.parametrize("line", ["This line ends like a sentence.", " A bullet point", "Li = Ri-1", "word"])
    def test_non_headings_are_ignored(self, line):
        from app.ingestion.chunker import _is_heading

        assert not _is_heading(line)


def test_pdf_symbol_font_bullets_become_real_bullets():
    from app.ingestion.parsers import _clean_pdf_text

    assert _clean_pdf_text("\uf0b7 First point\n\uf0a7 Second") == "• First point\n• Second"
