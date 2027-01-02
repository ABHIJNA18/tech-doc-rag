# ---------------------------------------------------------
# compare_retrievers.py
#
# Search-only comparison of retrieval methods (e.g. vector, bm25,
# hybrid) on the golden set, before paying for full evaluation runs.
#
# For every answerable golden question, each method searches the docs
# and returns its top k chunk IDs. Because the golden set records which
# chunks hold each answer (the evidence), we can check where those
# chunks ended up: hit@1/3/5, MRR and evidence recall, computed by the
# same retrieval_checks() that score_eval.py uses for graded runs.
# No answers are generated and nothing is graded. The only API calls are
# the question embeddings for vector search (well under $0.001) and, for
# hybrid_rerank, one Cohere call per question (about $0.02 in total).
# The search is called directly, so nothing is traced in Langfuse.
#
# Output (printed, and saved in eval/results/<run_name>/):
#   retrieval_comparison.json   all ranks and averages
#   retrieval_comparison.md     the same as readable tables:
#       overall (with search time), per question type, and per question
#       (where the evidence ranked with each method, better/worse than
#       the first). For hybrid_rerank also: was the evidence among the
#       candidates the reranker got to see?
#
# Search time leaves out pauses caused by Cohere's rate limit (a trial
# key allows 10 requests per minute); those are reported separately.
#
# Usage:
#   python scripts/compare_retrievers.py
#   python scripts/compare_retrievers.py --modes vector,hybrid --run-name search_only_trial
#   python scripts/compare_retrievers.py --modes hybrid,hybrid_rerank --run-name phase2_rerank_search_only
# ---------------------------------------------------------

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Search only: never send traces to Langfuse.
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""

# Make src/ and the other scripts importable when running this file as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag import config  # noqa: E402
from rag.documents import load_chunks  # noqa: E402
from rag.golden_set import (  # noqa: E402
    QUESTION_TYPES,
    evidence_chunk_ids,
    find_golden_set_problems,
    load_golden_set,
    retrieval_checks,
)
from rag.reranker import RerankerError  # noqa: E402
from rag.retrieval import RETRIEVERS, HybridRerankRetriever, get_retriever, retrieval_settings  # noqa: E402
from run_eval import file_sha256, git_commit_and_dirty  # noqa: E402


# Searches every answerable question with one method and checks where its evidence chunks ranked.
def search_checks_for_method(golden_records: list[dict[str, Any]], mode: str, top_k: int) -> dict[str, dict[str, Any]]:
    retriever = get_retriever(mode)
    checks_by_question = {}

    for golden_record in golden_records:
        rerank_checks = {}
        retry_wait_seconds = 0.0
        started = time.perf_counter()

        if isinstance(retriever, HybridRerankRetriever):
            reranked_search = retriever.search_with_details(golden_record["question"], top_k)
            retrieved_chunks = reranked_search.results
            retry_wait_seconds = reranked_search.retry_wait_seconds
            rerank_checks = {
                "candidates": len(reranked_search.candidate_chunk_ids),
                "evidence_in_candidates": bool(
                    evidence_chunk_ids(golden_record) & set(reranked_search.candidate_chunk_ids)
                ),
                "billed_input_tokens": reranked_search.billed_input_tokens,
                "retry_wait_seconds": round(retry_wait_seconds, 3),
            }
        else:
            retrieved_chunks = retriever.search(golden_record["question"], top_k)

        search_seconds = time.perf_counter() - started - retry_wait_seconds
        retrieved_chunk_ids = [item.chunk["chunk_id"] for item in retrieved_chunks]
        checks_by_question[golden_record["id"]] = {
            **retrieval_checks(golden_record, retrieved_chunk_ids),
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "search_seconds": round(search_seconds, 3),
            **rerank_checks,
        }

    return checks_by_question


# Works out the typical (median) and slow-end (p95) search time of one method.
def search_time_summary(question_checks: list[dict[str, Any]]) -> dict[str, float]:
    search_times = [checks["search_seconds"] for checks in question_checks]

    return {
        "p50": round(statistics.median(search_times), 3),
        "p95": round(statistics.quantiles(search_times, n=20, method="inclusive")[18], 3),
    }


# Sums up what the reranker was given: how many chunks, missed evidence, tokens, cost and waiting time.
def rerank_summary(checks_by_question: dict[str, dict[str, Any]]) -> dict[str, Any]:
    question_checks = list(checks_by_question.values())
    billed_input_tokens = sum(checks["billed_input_tokens"] for checks in question_checks)
    price_per_1m_tokens = config.RERANKER_PRICES_USD_PER_1M_TOKENS.get(config.RERANKER_MODEL)

    return {
        "candidates_mean": round(statistics.mean(checks["candidates"] for checks in question_checks), 1),
        "evidence_not_in_candidates": [
            question_id for question_id, checks in checks_by_question.items() if not checks["evidence_in_candidates"]
        ],
        "billed_input_tokens": billed_input_tokens,
        "cost_usd": None if price_per_1m_tokens is None else round(billed_input_tokens * price_per_1m_tokens / 1e6, 6),
        "retry_wait_seconds": round(sum(checks["retry_wait_seconds"] for checks in question_checks), 1),
    }


# Writes one readable line about what the reranker was given.
def rerank_summary_line(mode: str, summary: dict[str, Any]) -> str:
    missed = ", ".join(summary["evidence_not_in_candidates"]) or "none"
    cost = "unknown" if summary["cost_usd"] is None else f"${summary['cost_usd']:.4f}"

    return (
        f"- {mode}: {summary['candidates_mean']} candidates per question on average; evidence not among them: "
        f"{missed}; {summary['billed_input_tokens']} tokens billed ({cost}); {summary['retry_wait_seconds']}s "
        f"spent on retries (not part of the search time)"
    )


# Averages the search checks of a group of questions (rates as 0-1, MRR and recall as means).
def average_search_checks(question_checks: list[dict[str, Any]]) -> dict[str, Any]:
    multi_evidence = [checks for checks in question_checks if checks["evidence_items_total"] > 1]

    # Share of True values in a list (None when the list is empty).
    def rate(true_or_false_values: list[bool]) -> float | None:
        return round(sum(true_or_false_values) / len(true_or_false_values), 3) if true_or_false_values else None

    return {
        "questions": len(question_checks),
        "hit_at_1": rate([checks["hit_at_1"] for checks in question_checks]),
        "hit_at_3": rate([checks["hit_at_3"] for checks in question_checks]),
        "hit_at_5": rate([checks["hit_at_5"] for checks in question_checks]),
        "mrr": round(statistics.mean(checks["reciprocal_rank"] for checks in question_checks), 3),
        "evidence_recall": round(statistics.mean(checks["evidence_recall"] for checks in question_checks), 3),
        "all_evidence_found_multi": rate([checks["evidence_recall"] == 1 for checks in multi_evidence]),
    }


# Shows a 0-1 rate as a percentage, an average with 3 decimals, and "–" when there is nothing to show.
def format_value(value: Any, as_percent: bool) -> str:
    if value is None:
        return "–"

    return f"{value * 100:.0f}%" if as_percent else f"{value:.3f}"


# Describes where the evidence ranked, e.g. "3" or "–" when it was not in the top k.
def format_rank(rank: int | None) -> str:
    return "–" if rank is None else str(rank)


# Compares a method's evidence rank with the first method's: better, worse or the same.
def rank_change(first_method_rank: int | None, other_method_rank: int | None) -> str:
    missing_rank = 10**6
    first, other = first_method_rank or missing_rank, other_method_rank or missing_rank

    if other < first:
        return "better"
    if other > first:
        return "worse"
    return ""


# Writes the readable report: overall table, per-type table and per-question ranks.
def comparison_markdown(comparison: dict[str, Any]) -> str:
    modes = comparison["modes"]
    first_mode = modes[0]

    lines = [
        f"# Search-only comparison: {comparison['run_name']}",
        "",
        f"{comparison['answerable_questions']} answerable golden questions, top {comparison['settings']['top_k']} "
        f"chunks per method. No answers generated; the evidence chunks from the golden set are located in each "
        f"method's results.",
        "",
        "## Overall",
        "",
        "| Method | hit@1 | hit@3 | hit@5 | MRR | Evidence recall | All evidence found (multi-fact) | "
        "Search time p50 / p95 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for mode in modes:
        overall = comparison["overall"][mode]
        search_time = comparison["search_seconds"][mode]
        lines.append(
            f"| {mode} | {format_value(overall['hit_at_1'], True)} | {format_value(overall['hit_at_3'], True)} | "
            f"{format_value(overall['hit_at_5'], True)} | {format_value(overall['mrr'], False)} | "
            f"{format_value(overall['evidence_recall'], False)} | {format_value(overall['all_evidence_found_multi'], True)} | "
            f"{search_time['p50']:.2f}s / {search_time['p95']:.2f}s |"
        )

    if comparison["reranking"]:
        lines += ["", "## What the reranker was given", ""]
        lines += [rerank_summary_line(mode, summary) for mode, summary in comparison["reranking"].items()]

    lines += ["", "## By question type (hit@1 / hit@5 / MRR)", ""]
    lines.append("| Type | n | " + " | ".join(modes) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in modes) + " |")

    for question_type, by_mode in comparison["by_type"].items():
        cells = [
            f"{format_value(by_mode[mode]['hit_at_1'], True)} / {format_value(by_mode[mode]['hit_at_5'], True)} / "
            f"{format_value(by_mode[mode]['mrr'], False)}"
            for mode in modes
        ]
        lines.append(f"| {question_type} | {by_mode[first_mode]['questions']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        f"## Per question: rank of the first evidence chunk (– = not in the top {comparison['settings']['top_k']})",
        "",
        f"Changes are relative to {first_mode}. Only questions where some method differs are listed.",
        "",
        "| Question | Type | " + " | ".join(modes) + " | Changes |",
        "| --- | --- | " + " | ".join("---" for _ in modes) + " | --- |",
    ]

    for question_id, row in comparison["per_question"].items():
        ranks = [row["ranks"][mode] for mode in modes]
        if len(set(ranks)) == 1:
            continue

        changes = [
            f"{mode} {rank_change(row['ranks'][first_mode], row['ranks'][mode])}"
            for mode in modes[1:]
            if rank_change(row["ranks"][first_mode], row["ranks"][mode])
        ]
        lines.append(
            f"| {question_id} | {row['type']} | " + " | ".join(format_rank(rank) for rank in ranks) + f" | {', '.join(changes)} |"
        )

    lines.append("")
    return "\n".join(lines)


# Runs every chosen method on the golden questions, then prints and saves the comparison.
def main():
    parser = argparse.ArgumentParser(description="Compare retrieval methods on the golden set (search only)")
    parser.add_argument("--modes", default="vector,bm25,hybrid", help="comma separated; the first is the reference")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--run-name", help="folder name under eval/results (default: search_only_<timestamp>)")
    args = parser.parse_args()

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown_modes = [mode for mode in modes if mode not in RETRIEVERS]
    if unknown_modes:
        sys.exit(f"Unknown modes {unknown_modes}. Available: {', '.join(RETRIEVERS)}")

    golden_set_file = config.REPO_DIR / "eval" / "golden_set.jsonl"
    golden_records = load_golden_set(golden_set_file)
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in load_chunks(config.CHUNKS_FILE)}
    problems = find_golden_set_problems(golden_records, chunks_by_id)
    if problems:
        sys.exit("Golden set has problems; run scripts/validate_golden_set.py:\n  " + "\n  ".join(problems))

    answerable_records = [record for record in golden_records if record["answerable"]]
    started_at = datetime.now(timezone.utc)
    run_name = args.run_name or f"search_only_{started_at:%Y%m%d-%H%M}"

    # Set up every method first, so a missing key stops the run before any search.
    try:
        for mode in modes:
            get_retriever(mode)
    except RerankerError as error:
        sys.exit(str(error))

    print(f"Searching {len(answerable_records)} answerable questions with: {', '.join(modes)} (top {args.top_k}) ...")
    checks_by_mode = {mode: search_checks_for_method(answerable_records, mode, args.top_k) for mode in modes}

    git_commit, git_dirty = git_commit_and_dirty()
    comparison = {
        "run_name": run_name,
        "created_at": started_at.isoformat(timespec="seconds"),
        "modes": modes,
        "answerable_questions": len(answerable_records),
        "settings": {
            "top_k": args.top_k,
            "embedding_model": config.EMBEDDING_MODEL,
            **{f"{mode}_settings": retrieval_settings(mode) for mode in modes if retrieval_settings(mode)},
        },
        "corpus_chunks_sha256": file_sha256(config.CHUNKS_FILE),
        "golden_set_sha256": file_sha256(golden_set_file),
        "git": {"commit": git_commit, "dirty": git_dirty},
        "overall": {
            mode: average_search_checks(list(checks_by_mode[mode].values())) for mode in modes
        },
        "search_seconds": {mode: search_time_summary(list(checks_by_mode[mode].values())) for mode in modes},
        "reranking": {
            mode: rerank_summary(checks_by_mode[mode]) for mode in modes if mode == HybridRerankRetriever.name
        },
        "by_type": {
            question_type: {
                mode: average_search_checks(
                    [checks_by_mode[mode][record["id"]] for record in answerable_records if record["type"] == question_type]
                )
                for mode in modes
            }
            for question_type in QUESTION_TYPES
            if any(record["type"] == question_type for record in answerable_records)
        },
        "per_question": {
            record["id"]: {
                "type": record["type"],
                "ranks": {mode: checks_by_mode[mode][record["id"]]["first_evidence_rank"] for mode in modes},
                "evidence_found": {
                    mode: f"{checks_by_mode[mode][record['id']]['evidence_items_found']}/"
                    f"{checks_by_mode[mode][record['id']]['evidence_items_total']}"
                    for mode in modes
                },
                "retrieved_chunk_ids": {mode: checks_by_mode[mode][record["id"]]["retrieved_chunk_ids"] for mode in modes},
            }
            for record in answerable_records
        },
    }

    run_dir = config.EVAL_RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "retrieval_comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = comparison_markdown(comparison)
    (run_dir / "retrieval_comparison.md").write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"Saved retrieval_comparison.json and retrieval_comparison.md in {run_dir}")


if __name__ == "__main__":
    main()
