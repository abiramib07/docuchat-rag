# DocuChat — Chat With Your Docs

Upload PDFs, text or Markdown files and ask questions about them. Answers stream in, cite the exact passage they came from, and when the documents don't cover a question DocuChat says so instead of guessing.

> Assignment option 1 (Chat With Your Docs). Design notes written before implementation: [docs/DESIGN.md](docs/DESIGN.md).

![screenshot](docs/screenshot.png) <!-- add screenshot -->

---

## Quick start

**Requirements:** Python 3.12+ (tested on 3.14), an Anthropic API key. Docker optional.

```bash
git clone <repo-url> && cd RAG
cp .env.example .env           # then put your ANTHROPIC_API_KEY in .env

# Option A: local
python -m venv .venv
.venv/Scripts/activate         # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
uvicorn app.main:create_app --factory --reload
# open http://localhost:8000 and drop in the files from sample_docs/

# Option B: Docker
docker compose up --build
```

The first start downloads the embedding model (~130 MB, cached afterwards; baked into the Docker image).

```bash
pytest                       # 46 tests, no network or API key needed (fake embedder + fake LLM)
python -m eval.run_eval      # retrieval eval on sample_docs (real embedder, no LLM calls)
```

---

## Architecture

```mermaid
flowchart LR
    UI[Browser<br/>HTML/CSS/JS] -- upload --> API[FastAPI]
    UI -- question + recent history --> API
    API -- SSE: sources, tokens, done --> UI

    subgraph Ingestion
      P[Parse<br/>pypdf, page-aware] --> C[Chunk<br/>~1000 chars, 150 overlap] --> E[Embed<br/>bge-small, local]
    end
    subgraph Answering
      R[Hybrid retrieve<br/>vector + BM25 → RRF] --> G{Relevance gate<br/>max cosine ≥ 0.55?}
      G -- no --> N[“Not in your documents”<br/>no LLM call]
      G -- yes --> L[Claude, streaming<br/>sources in prompt] --> V[Citation check]
    end
    API --> P
    E --> S[(Qdrant<br/>embedded or server)]
    API --> R
    S --> R
```

| Module | Responsibility |
|---|---|
| `app/ingestion/` | Parse files into pages; split pages into chunks (never across pages, so every chunk has a page number) |
| `app/embeddings.py` | `Embedder` interface + local fastembed implementation |
| `app/store.py` | Vector store on Qdrant: embedded mode (folder on disk) by default, Qdrant server/Cloud when `QDRANT_URL` is set |
| `app/retrieval.py` | BM25 + vector candidates, Reciprocal Rank Fusion, relevance gate |
| `app/prompts.py` | System prompt, source formatting, follow-up query, citation clean-up |
| `app/llm.py` | `LLM` interface + Claude streaming client with error mapping |
| `app/rag.py` | Orchestrates ingest and one chat turn; emits events; writes the per-request log line |
| `app/main.py` | HTTP routes, validation, SSE, app factory (dependency injection for tests) |
| `app/static/` | The UI |

The server is **stateless**: chat history lives in the browser and the last few turns are sent with each question. This keeps the backend horizontally scalable with no session store.

---

## RAG / LLM approach and decisions

### Chunking
Recursive splitting: paragraph → line → sentence → word, packed to ~1000 characters (~200–250 tokens) with ~150 characters of overlap. Small enough that a chunk is about one thing (precise retrieval and precise citations), large enough to keep the surrounding context. Chunks never cross a page boundary, so each citation points to exactly one page. Overlap is best-effort: if the next paragraph nearly fills a chunk on its own, it starts clean rather than exceeding the size limit.

**Considered:** fixed-size token windows (simpler, but cut sentences in half), semantic/LLM-based chunking (better boundaries, but an extra model pass on every upload).

### Embedding model
`BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU). Free, no second API key, documents never leave the machine during indexing, fast to start. **Trade-off:** English-focused and less accurate than large hosted embedding models. Because it sits behind the `Embedder` interface, switching to a hosted model is one new class. Note: changing the model requires re-indexing (vectors from different models aren't comparable), which is why the original files are kept in `data/uploads/`.

### Vector database
**Qdrant.** It has an *embedded* mode: it runs inside the app process and persists to `data/qdrant/`, so local development needs no server and no Docker. The same client code talks to a Qdrant server or Qdrant Cloud when `QDRANT_URL` is set, which is the production path (HNSW index, replication, horizontal scaling). Chunk text and metadata live in the point payload; deleting a document is a single filter on `doc_id`.

| Considered | Why not (for this project) |
|---|---|
| Chroma | Also embeddable and simple; heavier dependency tree and a less mature server/production story. A close second. |
| pgvector | Excellent in production, especially if you already run Postgres, but needs a database server even for local development. |
| FAISS | A search index, not a database: no metadata, no delete-by-document, no persistence model, so I'd still be writing the storage layer. |

I started with a ~100-line NumPy store (exact cosine, saved to disk) behind the same interface and swapped it for Qdrant without touching the retrieval, RAG or API code. The retrieval eval gave identical numbers before and after, as expected for exact search on a small corpus.

### Retrieval
Hybrid: top-20 by vector similarity + top-20 by BM25, merged with **Reciprocal Rank Fusion**, top 5 sent to the model. Embeddings match meaning ("get my money back" → refund policy) but are weak on exact tokens like `NB-204`; BM25 is the opposite. RRF combines rankings using rank positions only, so there are no weights to tune.

Measured on the sample corpus (`python -m eval.run_eval`):

| | hit@1 | hit@5 | MRR |
|---|---|---|---|
| vector only | 0.80 | 1.00 | 0.88 |
| **hybrid (BM25 + vector, RRF)** | **0.87** | **1.00** | **0.92** |

**Follow-up questions:** the retrieval query is the previous user question plus the current one, so "and how much does it cost?" still finds the right passages. It's a cheap heuristic; an LLM query-rewrite step is the upgrade path (adds latency and cost per turn).

### Relevance gate (guardrail #1)
If the best cosine similarity is below **0.55**, the app answers "I couldn't find that in your documents" **without calling the LLM**: no hallucination risk, no cost. The threshold comes from the eval, not a guess: off-topic questions scored at most 0.52, answerable ones at least 0.58. (I first set 0.35 from intuition; the eval showed bge's scores are compressed and that value blocked nothing.)

What the gate *can't* catch: **near-miss** questions that use the documents' vocabulary but aren't answered by them, e.g. "What's the refund policy for the *gym membership*?" scores 0.66, the same as real answers. Those are handled by the second layer, the prompt, which instructs the model to say the documents don't cover it. The eval lists these separately to make that limit explicit.

### LLM
Claude Opus 5.5 (`claude-opus-5-5`), streamed. Chosen for strong instruction following, which matters most here: "only use the sources", "cite every claim", "say when you don't know". It runs at **low effort** because grounded Q&A over ~3k tokens of context doesn't need deep reasoning, which keeps latency and cost down. Server-side refusal fallback is enabled, and `stop_reason` is checked (`refusal`, `max_tokens`). The model is configurable via `LLM_MODEL`; a smaller model is the first lever to pull for cost at scale, after measuring quality on an answer-level eval.

### Prompt and context management
- **Fixed system prompt** with the rules (grounding, citations, admitting gaps, handling conflicting sources, concise Markdown).
- **Sources go in the final user turn** as `<source id="n" file="…" page="…">` elements, followed by the question.
- **Bounded context:** the top 5 chunks plus the last 3 exchanges (answers without their old sources), so a prompt stays at a few thousand tokens no matter how long the chat runs.
- Prompt caching isn't used: the fixed prefix is far below the minimum cacheable size, so it would do nothing. It becomes worthwhile if the system prompt grows (e.g. few-shot examples).

### Guardrails
| Risk | What the app does |
|---|---|
| Hallucination | Relevance gate; "answer only from sources" prompt; citations to non-existent sources are stripped and logged |
| Prompt injection in documents | Sources are delimited and declared untrusted data; the model has no tools, so injected text can't trigger actions |
| Bad input | File type and size limits, filename sanitising, question length limit, history must alternate user/assistant |
| XSS from model output | The UI escapes all HTML before applying its minimal Markdown formatting |
| API failures | SDK retries on 429/5xx; errors are mapped to friendly messages; once streaming has started, failures arrive as an `error` event |
| Secrets | Key only from environment; `.env` is git-ignored |

### Quality and observability
- **Tests:** 46 pytest tests covering chunking edge cases, store persistence and deletion, RRF and the gate, prompt building, citation clean-up, and the full HTTP flow (upload → stream → done, error and refusal paths, validation). Fakes for the embedder and LLM make them fast and deterministic.
- **Eval:** retrieval-level metrics (hit@k, MRR, gate accuracy) on a labelled question set; free to run, so it can gate changes to chunking or retrieval.
- **Logs:** one JSON line per request with `request_id` (also returned as the `X-Request-ID` header), `retrieve_ms`, `llm_first_token_ms`, `total_ms`, token usage, retrieved chunk ids with similarity, gate outcome and invalid citations. Example:
  ```json
  {"msg":"chat answered","request_id":"188f3ffa8b86","retrieve_ms":28,"max_similarity":0.475,"outcome":"below_relevance_threshold","total_ms":30}
  ```
- **In the UI**, every answer's retrieved passages are shown with their similarity scores, which makes retrieval problems visible while using the app.

---

## Key technical decisions

| Decision | Why |
|---|---|
| No LangChain / LlamaIndex | The pipeline is five steps. Writing it directly keeps every step readable, debuggable and unit-testable; a framework would add abstraction and upgrade churn without solving a problem I have. |
| Interfaces + dependency injection (`Embedder`, `LLM`, `create_app(...)`) | Tests run the real pipeline with fakes; swapping providers is local. |
| Stateless server, history in the client | Horizontal scaling without sticky sessions. Trade-off: history is lost on refresh. |
| Server-Sent Events over `fetch` | One-way token streaming over plain HTTP; simpler than WebSockets. |
| Plain HTML/JS frontend | No build step, one container, one port. I'd move to React/TypeScript once the UI grows past one screen. |
| Content-hash document ids | Re-uploading the same file is a no-op. |
| Gate on cosine, rank by RRF | RRF scores are relative (there is always a "best"); cosine says whether anything is actually relevant. |

## Engineering standards

**Followed:** small single-purpose modules; type hints throughout; Pydantic validation at the API boundary; configuration via environment variables (12-factor); errors handled at the edges with context in logs; pinned dependencies; atomic file writes; non-root, multi-stage Docker image with healthcheck; small, descriptive commits.

**Skipped (time):** authentication, CI pipeline, linting and type checking enforced in CI, load testing, async ingestion. The Docker setup was written but not run locally (Docker isn't installed on my development machine).

---

## Productionising on AWS / GCP / Azure

1. **Compute:** the API is stateless, so run the same container on ECS Fargate / Cloud Run / Azure Container Apps behind a load balancer, autoscaled on CPU and concurrent requests.
2. **Storage:** original files to S3 / GCS / Blob Storage; vectors to **Qdrant Cloud** or a self-hosted Qdrant cluster (set `QDRANT_URL`, no code change), with a `tenant_id` payload filter on every query. Users and document metadata go to Postgres. BM25 moves out of process memory to Qdrant sparse vectors or Postgres full-text search.
3. **Ingestion:** uploads go to object storage, then a queue (SQS / Pub/Sub), then a worker that parses, chunks and embeds, so large files don't block requests. Show indexing status in the UI.
4. **Embeddings at scale:** a hosted embedding API or a GPU embedding service; batch re-indexing jobs when the model changes.
5. **LLM:** Claude via the Claude API, or Amazon Bedrock / Vertex AI to stay inside the cloud account; per-tenant rate limits and token budgets; consider a cheaper model once an answer-quality eval exists.
6. **Security:** OIDC authentication; per-tenant isolation in every query; secrets in Secrets Manager / Secret Manager / Key Vault; malware and PII scanning on upload; WAF.
7. **Observability:** OpenTelemetry traces per stage, sent to CloudWatch / Cloud Trace / Grafana; dashboards and alerts on latency, error rate, gate rate and tokens; thumbs-up/down feedback in the UI feeding the eval set.
8. **Delivery:** CI running tests, lint and the retrieval eval as a quality gate; infrastructure as code (Terraform); staged rollouts.

---

## What I'd do next, with more time

1. **Answer-level evaluation:** a faithfulness and relevance check per answer (LLM-as-judge with spot-checked labels), run in CI alongside the retrieval eval.
2. **Better retrieval:** a cross-encoder re-ranker on the top 20; LLM query rewriting for follow-ups; metadata filters (e.g. "only search this document").
3. **More formats:** OCR for scanned PDFs, DOCX and HTML, table-aware chunking.
4. **Async ingestion** with progress, and **auth with multi-user libraries**.
5. **Persisted chat history** and user feedback capture.

Known limitations: scanned PDFs are rejected; the gate threshold is tuned on a small sample corpus and is model-specific; uploads are processed synchronously; there are no users or permissions.

---

## How I used AI tools

<!-- ✍️ Write this section yourself, in your own words. The reviewers explicitly check that it reflects your own process. Points you might cover:
- Which tool(s) you used, and for what (design discussion, scaffolding, tests, UI).
- How you worked: you asked for a design plan first, reviewed it before any code was written, then built step by step with a commit per step.
- How you kept the output to your standards: reviewing every diff, tests written alongside each module, running the eval rather than trusting defaults (e.g. the 0.35 → 0.55 threshold correction came from data).
- Your do's and don'ts with AI coding assistants (e.g. do: give it a plan and constraints, make it write tests, verify claims by running code; don't: accept code you can't explain, let it pick thresholds or libraries without evidence, let it write your reasoning).
- How you'd make this repeatable (e.g. a CLAUDE.md / contributing guide with conventions, tests and eval as the safety net).
-->
