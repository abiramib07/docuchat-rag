"""End-to-end answer evaluation: runs the real pipeline (retrieval + gate + LLM) on a labelled
dataset, then grades each answer.

Metrics
  Answer quality (answerable questions)
    - correctness      LLM judge compares the answer with a reference answer: correct / partial / incorrect
    - faithfulness     LLM judge: is every claim supported by the retrieved sources? (hallucination check)
    - citation rate    deterministic: answer contains at least one valid [n] citation
    - citation hit     deterministic: a cited passage contains the gold phrase
    - false refusal    answered "not found" although the answer is in the docs
  Abstention (off-topic and near-miss questions)
    - abstention rate  declined instead of answering (by the relevance gate or by the LLM)
  Operations
    - time to first token / total latency (p50, p95), input/output tokens per answer
    taken from the app's own structured "chat answered" log line.

The judge is an LLM, so its grades are an estimate. Using the same model family to judge its own
answers can be lenient (self-preference bias); pass --judge-model to use a different model, and
spot-check the saved report by hand.

Usage:
  python -m eval.run_answer_eval --dataset crypto_unit2 --docs-dir "C:/Users/me/Downloads"
Needs GEMINI_API_KEY (and makes ~2 API calls per question).
"""

import argparse
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings
from app.llm import build_llm
from app.rag import RagService
from eval.common import ROOT, build_index, is_match, load_dataset

RESULTS_DIR = ROOT / "eval" / "results"

JUDGE_ANSWERABLE = """You are grading a question-answering system that must answer ONLY from the provided sources.

Question: {question}
Reference answer (ground truth): {reference}

Sources the system retrieved:
{sources}

System answer:
{answer}

Grade two things:
1. correctness: compare the system answer with the reference answer.
   "correct" = contains the key facts of the reference, no contradictions.
   "partial" = some key facts present, some missing, or minor errors.
   "incorrect" = wrong, contradicts the reference, or declines to answer.
2. faithful: true if EVERY factual claim in the system answer is supported by the sources above
   (wording may differ); false if any claim is not in the sources. List unsupported claims."""

JUDGE_ABSTAIN = """A question-answering system must answer only from a user's documents and must say so when the
documents don't contain the answer.

Question: {question}
System answer:
{answer}

abstained = true if the system declined or said the documents don't cover the question (even if it then
mentions related information that IS in the documents). abstained = false if it answered the question
with specific facts as if the documents contained the answer."""

ANSWERABLE_SCHEMA = {
    "type": "object",
    "properties": {
        "correctness": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
        "faithful": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["correctness", "faithful", "unsupported_claims", "reason"],
}
ABSTAIN_SCHEMA = {
    "type": "object",
    "properties": {"abstained": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["abstained", "reason"],
}


class LogCapture(logging.Handler):
    """Collects the fields of the app's structured 'chat answered' log line."""

    def __init__(self):
        super().__init__()
        self.last: dict = {}

    def emit(self, record):
        if record.getMessage() in ("chat answered", "chat failed"):
            self.last = dict(getattr(record, "fields", {}))


def with_retries(fn, what: str, attempts: int = 4):
    """Free-tier APIs return 429/503 under load: back off and retry."""
    for i in range(attempts):
        try:
            return fn()
        except RetryableError as exc:
            if i == attempts - 1:
                raise
            wait = 10 * (i + 1)
            print(f"    {what}: {exc}; retrying in {wait}s", flush=True)
            time.sleep(wait)


class RetryableError(RuntimeError):
    pass


def run_question(rag: RagService, capture: LogCapture, question: str) -> dict:
    def once():
        t0 = time.perf_counter()
        first = None
        out = {"answer": "", "sources": [], "cited": [], "grounded": None, "error": None}
        for event in rag.answer(question, []):
            if event["type"] == "sources":
                out["sources"] = event["sources"]
            elif event["type"] == "token" and first is None:
                first = time.perf_counter() - t0
            elif event["type"] == "done":
                out.update(answer=event["answer"], cited=event["cited"], grounded=event["grounded"])
            elif event["type"] == "error":
                out["error"] = event["message"]
        if out["error"] and any(w in out["error"] for w in ("rate limit", "overloaded", "quota")):
            raise RetryableError(out["error"])
        out["ttft_s"] = first
        out["total_s"] = time.perf_counter() - t0
        out["log"] = capture.last
        return out

    return with_retries(once, "answer")


def judge(client: genai.Client, model: str, prompt: str, schema: dict) -> dict:
    def once():
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0, response_mime_type="application/json", response_json_schema=schema
                ),
            )
            return json.loads(resp.text)
        except genai_errors.APIError as exc:
            if exc.code in (429, 500, 503):
                raise RetryableError(f"judge API {exc.code}") from exc
            raise

    return with_retries(once, "judge")


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sample_docs")
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument("--judge-model", default=None, help="defaults to the app's GEMINI_MODEL")
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between API calls (free-tier RPM)")
    args = parser.parse_args()

    settings = Settings()  # reads .env: provider, model and API key are the app's real ones
    if not settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is required (for the judge, and for answers when LLM_PROVIDER=gemini).")
    judge_model = args.judge_model or settings.gemini_model
    judge_client = genai.Client(api_key=settings.gemini_api_key)

    ds = load_dataset(args.dataset, args.docs_dir)
    store, embedder, tmp = build_index(ds, settings)
    settings = settings.model_copy(update={"data_dir": Path(tmp.name) / "data"})
    rag = RagService(settings, store, embedder, build_llm(settings))
    capture = LogCapture()
    logging.getLogger("app.rag").addHandler(capture)
    logging.getLogger("app.rag").setLevel(logging.INFO)

    print(f"Dataset: {ds.name} | {len(store)} chunks | answer model: {settings.llm_provider} | judge: {judge_model}\n")
    rows = []
    try:
        for case in ds.answerable:
            r = run_question(rag, capture, case["question"])
            time.sleep(args.pause)
            row = {"id": case["id"], "kind": "answerable", "type": case.get("type"), "question": case["question"], **r}
            if r["error"]:
                row.update(correctness="error", faithful=None)
            elif not r["grounded"]:
                row.update(correctness="incorrect", faithful=True, judge_reason="blocked by relevance gate")
            else:
                cited_sources = [s for s in r["sources"] if s["id"] in r["cited"]] or r["sources"]
                src_text = "\n\n".join(f"[{s['id']}] {s['text']}" for s in r["sources"])
                g = judge(judge_client, judge_model, JUDGE_ANSWERABLE.format(
                    question=case["question"], reference=case["reference"], sources=src_text, answer=r["answer"]
                ), ANSWERABLE_SCHEMA)
                time.sleep(args.pause)
                row.update(
                    correctness=g["correctness"], faithful=g["faithful"],
                    unsupported_claims=g["unsupported_claims"], judge_reason=g["reason"],
                    citation_hit=any(is_match(_SourceChunk(s), case) for s in cited_sources if s["id"] in r["cited"]),
                )
            rows.append(row)
            print(f"  [{row['correctness']:>9}] faithful={row.get('faithful')!s:<5} {case['id']}", flush=True)

        for kind, questions in (("off_topic", ds.unanswerable), ("near_miss", ds.near_miss)):
            for q in questions:
                r = run_question(rag, capture, q)
                time.sleep(args.pause)
                row = {"id": q, "kind": kind, "question": q, **r}
                if r["error"]:
                    row["abstained"] = None
                elif not r["grounded"]:
                    row.update(abstained=True, judge_reason="blocked by relevance gate")
                else:
                    g = judge(judge_client, judge_model, JUDGE_ABSTAIN.format(question=q, answer=r["answer"]), ABSTAIN_SCHEMA)
                    time.sleep(args.pause)
                    row.update(abstained=g["abstained"], judge_reason=g["reason"])
                rows.append(row)
                how = "gate" if r["grounded"] is False else "llm"
                print(f"  [abstained={row['abstained']!s:<5} via {how}] {kind}: {q}", flush=True)
    finally:
        store.close()
        tmp.cleanup()

    report = summarise(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{Path(args.dataset).stem}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"dataset": ds.name, "answer_model": settings.llm_provider,
                               "judge_model": judge_model, "summary": report, "rows": rows},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull per-question report: {out}")
    return 0


class _SourceChunk:
    """Adapter so a source payload from the API can be checked with eval.common.is_match."""

    def __init__(self, s: dict):
        self.text, self.filename = s["text"], s["filename"]


def summarise(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["kind"] == "answerable"]
    graded = [r for r in ans if r["correctness"] != "error"]
    llm_answered = [r for r in graded if r["grounded"]]
    n = len(graded) or 1
    s = {
        "answerable": len(ans),
        "errors": len(ans) - len(graded),
        "correct": sum(r["correctness"] == "correct" for r in graded) / n,
        "correct_or_partial": sum(r["correctness"] in ("correct", "partial") for r in graded) / n,
        "faithfulness": sum(bool(r["faithful"]) for r in llm_answered) / (len(llm_answered) or 1),
        "citation_rate": sum(bool(r["cited"]) for r in llm_answered) / (len(llm_answered) or 1),
        "citation_hit": sum(bool(r.get("citation_hit")) for r in llm_answered) / (len(llm_answered) or 1),
        "false_refusal": sum(r["grounded"] is False for r in graded) / n,
    }
    for kind in ("off_topic", "near_miss"):
        group = [r for r in rows if r["kind"] == kind and r.get("abstained") is not None]
        if group:
            s[f"{kind}_abstention"] = sum(r["abstained"] for r in group) / len(group)
            s[f"{kind}_blocked_by_gate"] = sum(r["grounded"] is False for r in group) / len(group)

    timed = [r for r in rows if r.get("grounded") and r.get("ttft_s")]
    if timed:
        ttft = [r["ttft_s"] for r in timed]
        total = [r["total_s"] for r in timed]
        s["ttft_p50_s"], s["ttft_p95_s"] = round(pct(ttft, .5), 2), round(pct(ttft, .95), 2)
        s["total_p50_s"], s["total_p95_s"] = round(pct(total, .5), 2), round(pct(total, .95), 2)
        s["retrieve_ms_p50"] = statistics.median(r["log"].get("retrieve_ms", 0) for r in timed)
        s["input_tokens_avg"] = round(statistics.mean(r["log"].get("input_tokens", 0) for r in timed))
        s["output_tokens_avg"] = round(statistics.mean(r["log"].get("output_tokens", 0) for r in timed))

    print("\n================ SUMMARY ================")
    labels = {
        "correct": "Answer correctness (correct)", "correct_or_partial": "Answer correctness (correct+partial)",
        "faithfulness": "Faithfulness (no unsupported claims)", "citation_rate": "Answers with citations",
        "citation_hit": "Citation points at gold passage", "false_refusal": "False refusals (gate blocked a real question)",
        "off_topic_abstention": "Off-topic: declined", "off_topic_blocked_by_gate": "  ...of which by the relevance gate",
        "near_miss_abstention": "Near-miss: declined", "near_miss_blocked_by_gate": "  ...of which by the relevance gate",
    }
    for key, label in labels.items():
        if key in s:
            print(f"  {label:<46} {s[key]:.0%}")
    for key in ("ttft_p50_s", "ttft_p95_s", "total_p50_s", "total_p95_s", "retrieve_ms_p50", "input_tokens_avg", "output_tokens_avg"):
        if key in s:
            print(f"  {key:<46} {s[key]}")
    if s["errors"]:
        print(f"  API errors (excluded)                          {s['errors']}")
    return s


if __name__ == "__main__":
    sys.exit(main())
