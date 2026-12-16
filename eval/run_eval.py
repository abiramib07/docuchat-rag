"""Retrieval evaluation on the bundled sample documents.

Measures retrieval only (no LLM calls), so it's free, fast and deterministic:
  - hit@1 / hit@k: is a chunk containing the expected passage ranked first / in the top k?
  - MRR: mean reciprocal rank of the first correct chunk
  - vector-only vs hybrid, to justify adding BM25
  - relevance gate: answerable questions must pass, unanswerable ones must be blocked

Usage:  python -m eval.run_eval [--threshold 0.35]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from app.config import Settings
from app.embeddings import FastEmbedEmbedder
from app.ingestion.chunker import Chunk, chunk_pages
from app.ingestion.parsers import parse_file
from app.retrieval import HybridRetriever
from app.store import VectorStore

ROOT = Path(__file__).resolve().parent.parent


def is_match(chunk: Chunk, case: dict) -> bool:
    return chunk.filename == case["file"] and case["expect"].lower() in chunk.text.lower()


def rank_of_first_match(chunks: list[Chunk], case: dict) -> int | None:
    return next((i + 1 for i, c in enumerate(chunks) if is_match(c, case)), None)


def summarise(name: str, ranks: list[int | None], k: int) -> None:
    n = len(ranks)
    hit1 = sum(r == 1 for r in ranks) / n
    hitk = sum(r is not None and r <= k for r in ranks) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"  {name:<12} hit@1={hit1:.2f}  hit@{k}={hitk:.2f}  MRR={mrr:.2f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=None, help="override MIN_RELEVANCE")
    args = parser.parse_args()

    settings = Settings(_env_file=None)
    threshold = args.threshold if args.threshold is not None else settings.min_relevance
    cases = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

    embedder = FastEmbedEmbedder(settings.embedding_model)
    with tempfile.TemporaryDirectory() as tmp:
        store = VectorStore(Path(tmp))
        for path in sorted((ROOT / "sample_docs").iterdir()):
            chunks = chunk_pages(
                parse_file(path.name, path.read_bytes()), path.stem, path.name,
                settings.chunk_size, settings.chunk_overlap,
            )
            store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
        print(f"Indexed {len(store)} chunks from sample_docs/\n")

        retriever = HybridRetriever(
            store, embedder, top_k=settings.top_k, candidate_k=settings.candidate_k, min_relevance=threshold
        )

        hybrid_ranks, vector_ranks, misses = [], [], []
        answerable_sims = []
        for case in cases["answerable"]:
            result = retriever.retrieve(case["question"])
            answerable_sims.append(result.max_similarity)
            r = rank_of_first_match([h.chunk for h in result.hits], case)
            hybrid_ranks.append(r)
            vec = [c for c, _ in store.search(embedder.embed_query(case["question"]), settings.top_k)]
            vector_ranks.append(rank_of_first_match(vec, case))
            if r is None:
                misses.append(case["question"])

        unanswerable_sims = [retriever.retrieve(q).max_similarity for q in cases["unanswerable"]]
        near_miss = [(q, retriever.retrieve(q).max_similarity) for q in cases.get("near_miss", [])]
        store.close()  # release Qdrant's file lock before the temp dir is deleted (Windows)

    k = settings.top_k
    print(f"Retrieval ({len(cases['answerable'])} answerable questions)")
    summarise("vector-only", vector_ranks, k)
    summarise("hybrid", hybrid_ranks, k)
    for q in misses:
        print(f"  MISS: {q}")

    passed = sum(s >= threshold for s in answerable_sims)
    blocked = sum(s < threshold for s in unanswerable_sims)
    print(f"\nRelevance gate (threshold={threshold})")
    print(f"  answerable passed:    {passed}/{len(answerable_sims)}   "
          f"min sim={min(answerable_sims):.3f}")
    print(f"  unanswerable blocked: {blocked}/{len(unanswerable_sims)}   "
          f"max sim={max(unanswerable_sims):.3f}")

    if near_miss:
        # On-topic vocabulary but not actually answered by the docs. Similarity can't separate
        # these from real answers, so they pass the gate by design and the LLM must decline
        # ("the documents don't say..."). Shown for visibility, not graded.
        print("\nNear-miss questions (gate can't catch these; the prompt handles them)")
        for q, s in near_miss:
            print(f"  sim={s:.3f}  {q}")

    ok = not misses and passed == len(answerable_sims) and blocked == len(unanswerable_sims)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
