"""End-to-end API tests with the fake embedder and LLM (no network, no model download)."""

import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMError
from app.main import create_app
from tests.fakes import FakeEmbedder, FakeLLM

DOC = (
    "Acme Leave Policy\n\n"
    "Employees receive 24 days of paid annual leave per year. "
    "Unused leave can be carried over up to a maximum of 5 days.\n\n"
    "Sick leave is unlimited but requires a doctor's note after 3 consecutive days."
)


@pytest.fixture
def llm():
    return FakeLLM("Employees get 24 days of annual leave [1]. See also [9].")


@pytest.fixture
def client(tmp_path, llm):
    settings = Settings(data_dir=tmp_path, min_relevance=0.2, _env_file=None)
    return TestClient(create_app(settings, embedder=FakeEmbedder(), llm=llm))


def _upload(client, name="policy.txt", content=DOC):
    return client.post("/api/documents", files={"file": (name, content.encode(), "text/plain")})


def _chat(client, question, history=None):
    resp = client.post("/api/chat", json={"question": question, "history": history or []})
    assert resp.status_code == 200
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    return resp, events


# ---- documents ---------------------------------------------------------------

def test_upload_list_delete(client):
    resp = _upload(client)
    assert resp.status_code == 201
    doc = resp.json()["document"]
    assert doc["filename"] == "policy.txt" and doc["chunks"] >= 1
    assert resp.json()["already_indexed"] is False

    assert [d["doc_id"] for d in client.get("/api/documents").json()] == [doc["doc_id"]]
    assert client.delete(f"/api/documents/{doc['doc_id']}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc['doc_id']}").status_code == 404


def test_duplicate_upload_is_idempotent(client):
    _upload(client)
    second = _upload(client, name="copy.txt")
    assert second.json()["already_indexed"] is True
    assert len(client.get("/api/documents").json()) == 1


def test_rejects_unsupported_type(client):
    resp = client.post("/api/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert resp.status_code == 415


def test_rejects_oversized_file(tmp_path):
    settings = Settings(data_dir=tmp_path, max_upload_mb=1, _env_file=None)
    c = TestClient(create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM()))
    assert _upload(c, content="a" * (1024 * 1024 + 10)).status_code == 413


def test_rejects_file_without_text(client):
    assert _upload(client, content="   ").status_code in (400, 422)


def test_filename_is_sanitised(client):
    doc = _upload(client, name="../../etc/evil.txt").json()["document"]
    assert doc["filename"] == "evil.txt"


# ---- chat --------------------------------------------------------------------

def test_answer_streams_sources_tokens_and_done(client, llm):
    _upload(client)
    resp, events = _chat(client, "How many days of annual leave do employees get?")

    assert resp.headers["content-type"].startswith("text/event-stream")
    assert "x-request-id" in resp.headers
    assert [e["type"] for e in events][0] == "sources"
    assert any(e["type"] == "token" for e in events)

    done = events[-1]
    assert done["type"] == "done" and done["grounded"] is True
    assert done["cited"] == [1]
    assert "[9]" not in done["answer"]  # hallucinated citation removed

    sources = events[0]["sources"]
    assert sources[0]["filename"] == "policy.txt" and sources[0]["page"] == 1

    # The model saw the sources inside the final user message
    prompt = llm.calls[0]["messages"][-1]["content"]
    assert "<source id=\"1\"" in prompt and "24 days" in prompt


def test_off_topic_question_skips_llm(client, llm):
    _upload(client)
    _, events = _chat(client, "Explain quantum chromodynamics lattice simulations")
    assert events[0] == {"type": "sources", "sources": []}  # weak matches aren't shown
    assert events[-1]["grounded"] is False
    assert "couldn't find" in events[-1]["answer"]
    assert llm.calls == []


def test_no_documents_yet(client, llm):
    _, events = _chat(client, "anything?")
    assert "no documents" in events[-1]["answer"].lower()
    assert llm.calls == []


def test_history_is_trimmed_and_passed_to_llm(client, llm):
    _upload(client)
    history = []
    for i in range(6):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    _chat(client, "How much annual leave can be carried over?", history)
    sent = llm.calls[0]["messages"]
    assert len(sent) == 2 * 3 + 1  # last 3 exchanges + new question
    assert sent[0] == {"role": "user", "content": "q3"}


class BrokenLLM(FakeLLM):
    def stream_answer(self, system, messages, result):
        raise LLMError("The model API returned an error (500).")
        yield  # makes this a generator, like the real implementation


def test_llm_error_becomes_error_event(tmp_path):
    settings = Settings(data_dir=tmp_path, min_relevance=0.2, _env_file=None)
    c = TestClient(create_app(settings, embedder=FakeEmbedder(), llm=BrokenLLM()))
    _upload(c)
    _, events = _chat(c, "How many days of annual leave do employees get?")
    assert events[-1] == {"type": "error", "message": "The model API returned an error (500)."}


def test_refusal_replaces_answer(tmp_path):
    class RefusingLLM(FakeLLM):
        def stream_answer(self, system, messages, result):
            yield from super().stream_answer(system, messages, result)
            result.stop_reason = "refusal"

    settings = Settings(data_dir=tmp_path, min_relevance=0.2, _env_file=None)
    c = TestClient(create_app(settings, embedder=FakeEmbedder(), llm=RefusingLLM()))
    _upload(c)
    _, events = _chat(c, "How many days of annual leave do employees get?")
    assert events[-1]["answer"] == "I can't help with that request." and events[-1]["cited"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "ok", "history": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
    ],
)
def test_invalid_chat_requests(client, payload):
    assert client.post("/api/chat", json=payload).status_code == 422


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok", "documents": 0}


def test_concurrent_uploads_of_same_file_index_once(client):
    """Regression: a user re-uploading while the first upload was still embedding
    used to index the document twice."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: _upload(client).json(), range(4)))

    assert sum(not r["already_indexed"] for r in results) == 1
    docs = client.get("/api/documents").json()
    assert len(docs) == 1 and docs[0]["chunks"] == results[0]["document"]["chunks"]
