from app.ingestion.chunker import Chunk
from app.store import VectorStore
from tests.fakes import FakeEmbedder

emb = FakeEmbedder()


def _add(store: VectorStore, doc_id: str, texts: list[str], filename: str = "f.txt") -> None:
    chunks = [Chunk(doc_id, filename, 1, i, t) for i, t in enumerate(texts)]
    store.add(chunks, emb.embed_documents(texts))


def test_search_returns_most_similar_first(tmp_path):
    store = VectorStore(tmp_path)
    _add(store, "d1", ["cats purr and sleep", "rockets fly to orbit", "dogs bark loudly"])
    results = store.search(emb.embed_query("why do rockets fly"), k=2)
    assert results[0][0].text == "rockets fly to orbit"
    assert results[0][1] >= results[1][1]


def test_search_on_empty_store(tmp_path):
    assert VectorStore(tmp_path).search(emb.embed_query("anything"), k=5) == []


def test_k_larger_than_store(tmp_path):
    store = VectorStore(tmp_path)
    _add(store, "d1", ["one", "two"])
    assert len(store.search(emb.embed_query("one"), k=10)) == 2


def test_delete_document(tmp_path):
    store = VectorStore(tmp_path)
    _add(store, "d1", ["alpha text"])
    _add(store, "d2", ["beta text"])
    assert store.delete_document("d1") is True
    assert store.delete_document("missing") is False
    assert [d["doc_id"] for d in store.documents()] == ["d2"]
    assert store.search(emb.embed_query("alpha"), k=5)[0][0].doc_id == "d2"


def test_delete_last_document_then_add(tmp_path):
    store = VectorStore(tmp_path)
    _add(store, "d1", ["alpha"])
    store.delete_document("d1")
    assert len(store) == 0
    _add(store, "d2", ["beta"])
    assert len(store) == 1


def test_persists_across_instances(tmp_path):
    store = VectorStore(tmp_path)
    _add(store, "d1", ["persist me"], filename="keep.md")
    store.close()  # embedded Qdrant allows one client per folder
    reloaded = VectorStore(tmp_path)
    assert len(reloaded) == 1
    assert reloaded.documents()[0] == {"doc_id": "d1", "filename": "keep.md", "chunks": 1, "pages": 1}


def test_version_bumps_on_change(tmp_path):
    store = VectorStore(tmp_path)
    v0 = store.version
    _add(store, "d1", ["x"])
    assert store.version > v0


def test_re_adding_same_chunks_does_not_duplicate(tmp_path):
    store = VectorStore(tmp_path)
    _add(store, "d1", ["alpha", "beta"])
    _add(store, "d1", ["alpha", "beta"])
    assert len(store) == 2
    assert store.documents()[0]["chunks"] == 2
