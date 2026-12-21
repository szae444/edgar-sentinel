"""Build the static GitHub Pages interactive bundle in docs/ from live DB + eval reports."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from edgar_sentinel.config import settings
from edgar_sentinel.ingestion.sec_client import ingest_sample_corpus
from edgar_sentinel.storage.database import SentinelDatabase


def main() -> None:
    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    db = SentinelDatabase(settings.edgar_db_path)
    if db.get_summary_stats()["chunks_hierarchical"] == 0:
        ingest_sample_corpus(db)

    with db.read_only_conn() as conn:
        companies = [dict(r) for r in conn.execute("SELECT * FROM companies ORDER BY ticker").fetchall()]
        facts = [
            dict(r)
            for r in conn.execute(
                "SELECT ticker, company_name, metric, value, unit, fiscal_year, fiscal_period, "
                "form_type, filed_date, raw_xbrl_tag FROM financial_facts "
                "WHERE fiscal_period = 'FY' AND fiscal_year >= 2022 "
                "ORDER BY ticker, fiscal_year DESC, metric"
            ).fetchall()
        ]
        chunks = [
            dict(r)
            for r in conn.execute(
                "SELECT chunk_id, doc_id, ticker, form_type, fiscal_year, section, page_ref, text "
                "FROM filing_chunks WHERE chunking_strategy = 'hierarchical' ORDER BY chunk_id"
            ).fetchall()
        ]

    ablation_path = Path("evals/reports/ablation_report.json")
    redteam_path = Path("evals/reports/redteam_report.json")

    bundle = {
        "stats": {
            "db": db.get_summary_stats(),
            "embedding_backend": "fastembed (live) / edge-bm25+ (pages)",
            "reranker_backend": "ms-marco-MiniLM-L-6-v2",
            "refusal_threshold": settings.retrieval_refusal_threshold,
        },
        "companies": companies,
        "facts": facts,
        "chunks": chunks,
        "reports": {
            "ablation": json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else None,
            "redteam": json.loads(redteam_path.read_text(encoding="utf-8")) if redteam_path.exists() else None,
        },
    }

    (docs_dir / "data.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    # Copy index.html into docs/index.html (it auto-detects static GitHub Pages vs live FastAPI)
    shutil.copyfile("src/edgar_sentinel/api/static/index.html", docs_dir / "index.html")
    print(f"Built docs/ bundle: {len(facts)} FY facts, {len(chunks)} hierarchical chunks.")


if __name__ == "__main__":
    main()
