import pytest

from app.ingestion.chunker import Chunk
from app.retrieval import HybridRetriever, reciprocal_rank_fusion
from app.store import VectorStore
from tests.fakes import FakeEmbedder

emb = FakeEmbedder()

CORPUS = [
    "The refund policy allows returns within 30 days of purchase.",
    "Shipping takes 5 to 7 business days within the country.",
    "Error code E1234 means the payment gateway timed out.",
    "Our office is closed on public holidays.",
    "Premium members get free shipping on all orders.",
]


@pytest.fixture
def store(tmp_path):
    s = VectorStore(tmp_path)
    chunks = [Chunk("doc", "faq.txt", 1, i, t) for i, t in enumerate(CORPUS)]
    s.add(chunks, emb.embed_documents(CORPUS))
    return s


def _retriever(store, min_relevance=0.2, top_k=3):
    return HybridRetriever(store, emb, top_k=top_k, candidate_k=10, min_relevance=min_relevance)


def test_rrf_rewards_items_ranked_well_in_both_lists():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])
    assert max(scores, key=scores.get) == "b"


def test_relevant_question_finds_right_chunk(store):
    result = _retriever(store).retrieve("how many days do I have to return a purchase for a refund?")
    assert result.is_relevant
    assert "refund policy" in result.hits[0].chunk.text


def test_exact_token_found_by_keyword_search(store):
    result = _retriever(store).retrieve("E1234")
    assert "E1234" in result.hits[0].chunk.text


def test_returns_at_most_top_k(store):
    assert len(_retriever(store, top_k=2).retrieve("shipping").hits) == 2


def test_gate_rejects_unrelated_question(store):
    result = _retriever(store, min_relevance=0.5).retrieve("quantum chromodynamics lattice")
    assert not result.is_relevant


def test_empty_store(tmp_path):
    result = _retriever(VectorStore(tmp_path)).retrieve("anything")
    assert result.hits == [] and not result.is_relevant


def test_bm25_rebuilds_after_store_changes(store):
    retriever = _retriever(store)
    retriever.retrieve("warmup")  # builds BM25
    new = "Gift cards never expire."
    store.add([Chunk("doc2", "gift.txt", 1, 0, new)], emb.embed_documents([new]))
    assert retriever.retrieve("gift cards expire").hits[0].chunk.doc_id == "doc2"
