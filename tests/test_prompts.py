from app.ingestion.chunker import Chunk
from app.prompts import build_messages, clean_citations, format_sources, retrieval_query
from app.retrieval import Hit


def _hit(text: str, filename: str = "a.pdf", page: int = 1) -> Hit:
    return Hit(Chunk("d", filename, page, 0, text), score=0.1, similarity=0.8)


def test_sources_are_numbered_and_tagged():
    out = format_sources([_hit("first", page=2), _hit("second", filename='x"y.pdf')])
    assert '<source id="1" file="a.pdf" page="2">\nfirst\n</source>' in out
    assert 'file="x&quot;y.pdf"' in out  # attribute can't be broken out of


def test_build_messages_puts_sources_in_last_user_turn():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    msgs = build_messages("What is X?", [_hit("X is 1")], history)
    assert msgs[:2] == history
    assert msgs[-1]["role"] == "user"
    assert "X is 1" in msgs[-1]["content"] and msgs[-1]["content"].endswith("Question: What is X?")


def test_retrieval_query_includes_previous_user_question():
    history = [{"role": "user", "content": "Tell me about plan A"}, {"role": "assistant", "content": "..."}]
    assert retrieval_query("and its price?", history) == "Tell me about plan A\nand its price?"
    assert retrieval_query("standalone", []) == "standalone"


def test_clean_citations_drops_invalid_ids():
    text, valid, invalid = clean_citations("A [1]. B [3][1]. C [7].", num_sources=3)
    assert text == "A [1]. B [3][1]. C ."
    assert valid == [1, 3]
    assert invalid == [7]
