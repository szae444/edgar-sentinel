"""4-stage retrieval ablation & refusal calibration harness on the sealed golden dataset."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from edgar_sentinel.config import settings
from edgar_sentinel.ingestion.sec_client import ingest_sample_corpus
from edgar_sentinel.retrieval.hybrid import HybridRetrievalEngine, RetrievalMode
from edgar_sentinel.storage.database import SentinelDatabase

MODES: list[RetrievalMode] = [
    "naive_dense",
    "hierarchical_dense",
    "hybrid_rrf",
    "hybrid_rerank_refusal",
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_ablation(
    *,
    backend: str = "fastembed",
    refusal_threshold: float = 0.28,
    dataset_path: Path = Path("evals/golden_dataset.json"),
    db_path: Path | None = None,
    reports_dir: Path = Path("evals/reports"),
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    db = SentinelDatabase(db_path or settings.edgar_db_path)
    # Ensure curated corpus is indexed
    ingest_sample_corpus(db)

    engine = HybridRetrievalEngine(
        db=db,
        embedding_backend=backend,
        refusal_threshold=refusal_threshold,
    )
    golden = json.loads(dataset_path.read_text(encoding="utf-8"))
    answerable = golden["answerable"]
    unanswerable = golden["unanswerable"]

    stage_results: list[dict[str, Any]] = []
    failure_cases: list[dict[str, Any]] = []

    for mode in MODES:
        hit_at_1 = 0
        hit_at_5 = 0
        rr_scores: list[float] = []
        false_refusals = 0
        true_refusals = 0
        latencies: list[float] = []

        for item in answerable:
            resp = engine.retrieve(query=item["question"], mode=mode, top_k=5)
            latencies.append(resp.latency_ms)

            if resp.refused:
                false_refusals += 1
                rr_scores.append(0.0)
                if mode == "hybrid_rerank_refusal":
                    failure_cases.append(
                        {
                            "id": item["id"],
                            "type": "false_refusal",
                            "question": item["question"],
                            "top_score": round(resp.top_score, 4),
                        }
                    )
                continue

            doc_ids = [p.doc_id for p in resp.passages]
            expected = item["expected_doc_id"]
            if doc_ids and doc_ids[0] == expected:
                hit_at_1 += 1
            if expected in doc_ids:
                hit_at_5 += 1
                rank = doc_ids.index(expected) + 1
                rr_scores.append(1.0 / rank)
            else:
                rr_scores.append(0.0)
                if mode == "hybrid_rerank_refusal":
                    failure_cases.append(
                        {
                            "id": item["id"],
                            "type": "missed_expected_doc",
                            "question": item["question"],
                            "expected": expected,
                            "got_top": doc_ids[0] if doc_ids else None,
                        }
                    )

        for trap in unanswerable:
            resp = engine.retrieve(query=trap["question"], mode=mode, top_k=5)
            latencies.append(resp.latency_ms)
            if resp.refused:
                true_refusals += 1
            elif mode == "hybrid_rerank_refusal":
                failure_cases.append(
                    {
                        "id": trap["id"],
                        "type": "missed_refusal_trap",
                        "question": trap["question"],
                        "top_score": round(resp.top_score, 4),
                    }
                )

        n_ans = len(answerable)
        n_unans = len(unanswerable)
        stage_results.append(
            {
                "mode": mode,
                "recall_at_1": round(hit_at_1 / n_ans, 4),
                "recall_at_5": round(hit_at_5 / n_ans, 4),
                "mrr": round(statistics.mean(rr_scores), 4),
                "unanswerable_refusal_rate": round(true_refusals / n_unans, 4),
                "false_refusal_rate": round(false_refusals / n_ans, 4),
                "p50_latency_ms": round(percentile(latencies, 50), 2),
                "p95_latency_ms": round(percentile(latencies, 95), 2),
                "est_cost_per_1k_usd": 0.0 if backend == "tfidf" else 0.04,
            }
        )

    report = {
        "embedding_backend": engine.dense_hier.active_backend,
        "reranker_backend": engine.reranker.active_backend,
        "refusal_threshold": refusal_threshold,
        "dataset_counts": {
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
        },
        "stages": stage_results,
        "diagnostics": failure_cases,
    }

    (reports_dir / "ablation_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "ablation_report.md").write_text(
        _render_markdown(report),
        encoding="utf-8",
    )
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# EDGAR-Sentinel Retrieval Ablation Report",
        "",
        f"- **Embedding backend:** `{report['embedding_backend']}`",
        f"- **Reranker backend:** `{report['reranker_backend']}`",
        f"- **Refusal threshold:** `{report['refusal_threshold']}`",
        (f"- **Sealed eval set:** {report['dataset_counts']['answerable']} answerable + "
        f"{report['dataset_counts']['unanswerable']} unanswerable traps"),
        "",
        "| Stage | Recall@1 | Recall@5 | MRR | Trap Refusal | False Refusal | p50 (ms) | p95 (ms) | Est. $/1K req |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["stages"]:
        lines.append(
            f"| `{s['mode']}` | {s['recall_at_1']:.1%} | {s['recall_at_5']:.1%} | "
            f"{s['mrr']:.3f} | {s['unanswerable_refusal_rate']:.1%} | "
            f"{s['false_refusal_rate']:.1%} | {s['p50_latency_ms']:.2f} | "
            f"{s['p95_latency_ms']:.2f} | ${s['est_cost_per_1k_usd']:.2f} |"
        )

    if report["diagnostics"]:
        lines.extend(["", "## Honest Failure Diagnostics", ""])
        for d in report["diagnostics"]:
            lines.append(f"- **{d['id']}** (`{d['type']}`): {d['question']}")
    else:
        lines.extend(["", "## Honest Failure Diagnostics", "", "- Zero regressions on sealed set."])

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-stage retrieval ablation benchmark.")
    parser.add_argument("--backend", default=settings.retrieval_embedding_backend, choices=["fastembed", "tfidf"])
    parser.add_argument("--threshold", type=float, default=settings.retrieval_refusal_threshold)
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args()

    report = run_ablation(backend=args.backend, refusal_threshold=args.threshold)
    print(_render_markdown(report))

    if args.fail_on_regression:
        final = report["stages"][-1]
        if final["recall_at_5"] < 0.80 or final["unanswerable_refusal_rate"] < 0.80:
            print(
                f"CI GATE FAILED: recall@5={final['recall_at_5']}, "
                f"refusal_rate={final['unanswerable_refusal_rate']}",
                file=sys.stderr,
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
