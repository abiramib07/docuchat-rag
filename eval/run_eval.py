"""Retrieval evaluation (no LLM calls: free, fast, deterministic).

For each answerable question, is a chunk containing the gold passage retrieved, and how high?
  - hit@1 / hit@k (a.k.a. recall@k with one gold passage): found at rank 1 / within the top k
  - MRR: mean of 1/rank of the first correct chunk (0 if missed)
  - vector-only vs hybrid, to justify adding BM25
Relevance gate: answerable questions must pass it, off-topic ones must be blocked.

Usage:
  python -m eval.run_eval                                   # bundled sample docs
  python -m eval.run_eval --dataset crypto_unit2 --docs-dir "C:/Users/me/Downloads"
"""

import argparse
import sys
from collections import defaultdict

from app.config import Settings
from app.retrieval import HybridRetriever
from eval.common import build_index, check_labels, load_dataset, rank_of_first_match


def metrics(ranks: list[int | None], k: int) -> str:
    n = len(ranks)
    hit1 = sum(r == 1 for r in ranks) / n
    hitk = sum(r is not None and r <= k for r in ranks) / n
    mrr = sum(1 / r for r in ranks if r) / n
    return f"hit@1={hit1:.2f}  hit@{k}={hitk:.2f}  MRR={mrr:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sample_docs")
    parser.add_argument("--docs-dir", default=None, help="folder containing the dataset's documents")
    parser.add_argument("--threshold", type=float, default=None, help="override MIN_RELEVANCE")
    args = parser.parse_args()

    settings = Settings(_env_file=None)
    threshold = args.threshold if args.threshold is not None else settings.min_relevance
    k = settings.top_k
    ds = load_dataset(args.dataset, args.docs_dir)

    store, embedder, tmp = build_index(ds, settings)
    try:
        print(f"Dataset: {ds.name} | {len(ds.doc_paths)} document(s), {len(store)} chunks\n")
        bad_labels = check_labels(ds, store)
        if bad_labels:
            print(f"WARNING: gold phrase not found in any chunk (fix the labels): {bad_labels}\n")

        retriever = HybridRetriever(
            store, embedder, top_k=k, candidate_k=settings.candidate_k, min_relevance=threshold
        )
        hybrid, vector, by_type = [], [], defaultdict(list)
        misses, answerable_sims = [], []
        for case in ds.answerable:
            result = retriever.retrieve(case["question"])
            answerable_sims.append((result.max_similarity, case["id"]))
            r = rank_of_first_match([h.chunk for h in result.hits], case)
            hybrid.append(r)
            by_type[case.get("type", "all")].append(r)
            vec_chunks = [c for c, _ in store.search(embedder.embed_query(case["question"]), k)]
            vector.append(rank_of_first_match(vec_chunks, case))
            if r is None:
                misses.append(case["id"])

        off_topic = [(retriever.retrieve(q).max_similarity, q) for q in ds.unanswerable]
        near_miss = [(retriever.retrieve(q).max_similarity, q) for q in ds.near_miss]
    finally:
        store.close()  # release Qdrant's file lock before the temp dir is deleted (Windows)
        tmp.cleanup()

    print(f"Retrieval ({len(ds.answerable)} answerable questions, top {k})")
    print(f"  vector-only  {metrics(vector, k)}")
    print(f"  hybrid       {metrics(hybrid, k)}")
    if len(by_type) > 1:
        for t, ranks in sorted(by_type.items()):
            print(f"    {t:<11} (n={len(ranks):>2}) {metrics(ranks, k)}")
    for m in misses:
        print(f"  MISS: {m}")

    passed = [s for s, _ in answerable_sims if s >= threshold]
    blocked = [s for s, _ in off_topic if s < threshold]
    min_ans = min(answerable_sims)
    max_off = max(off_topic) if off_topic else (0.0, "")
    print(f"\nRelevance gate (threshold={threshold})")
    print(f"  answerable passed:    {len(passed)}/{len(answerable_sims)}   lowest sim={min_ans[0]:.3f} ({min_ans[1]})")
    print(f"  off-topic blocked:    {len(blocked)}/{len(off_topic)}   highest sim={max_off[0]:.3f} ({max_off[1]})")
    if off_topic and max_off[0] < min_ans[0]:
        print(f"  separable: any threshold in ({max_off[0]:.3f}, {min_ans[0]:.3f}) gives a perfect gate")
    elif off_topic:
        print("  NOT separable by similarity alone on this dataset")

    if near_miss:
        print("\nNear-miss questions (on-topic words, answer not in the docs; the prompt must handle these)")
        for s, q in near_miss:
            print(f"  sim={s:.3f} {'passes gate' if s >= threshold else 'blocked'}  {q}")

    ok = not misses and len(passed) == len(answerable_sims) and len(blocked) == len(off_topic)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
