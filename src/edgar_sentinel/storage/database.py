"""SQLite storage layer with explicit read-only URI sandboxing for agent/MCP queries."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edgar_sentinel.ingestion.chunker import FilingChunk
from edgar_sentinel.ingestion.xbrl_normalizer import NormalizedFact

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS companies (
    ticker TEXT PRIMARY KEY,
    cik TEXT NOT NULL,
    company_name TEXT NOT NULL,
    sector TEXT DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS financial_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cik TEXT NOT NULL,
    ticker TEXT NOT NULL,
    company_name TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    fiscal_period TEXT NOT NULL,
    form_type TEXT NOT NULL,
    filed_date TEXT NOT NULL,
    period_end TEXT NOT NULL,
    accession_number TEXT NOT NULL,
    raw_xbrl_tag TEXT NOT NULL,
    UNIQUE(ticker, metric, fiscal_year, fiscal_period)
);

CREATE TABLE IF NOT EXISTS filing_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    form_type TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    section TEXT NOT NULL,
    page_ref TEXT NOT NULL,
    text TEXT NOT NULL,
    token_estimate INTEGER NOT NULL,
    chunking_strategy TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    answer TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    trace_json TEXT NOT NULL,
    tokens_used INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_ticker_metric ON financial_facts(ticker, metric, fiscal_year);
CREATE INDEX IF NOT EXISTS idx_chunks_ticker_strategy ON filing_chunks(ticker, chunking_strategy);
"""


class SentinelDatabase:
    """Manages ingestion writes and strictly read-only agent/MCP queries."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def init_schema(self) -> None:
        with self._write_conn() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def _write_conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def read_only_conn(self) -> Iterator[sqlite3.Connection]:
        """Open SQLite in strict URI mode=ro + PRAGMA query_only=ON.

        Even if an upstream SQL validation check were bypassed via prompt injection,
        SQLite itself rejects any INSERT/UPDATE/DELETE/DROP/ATTACH/PRAGMA write.
        """
        resolved = self.db_path.resolve().as_posix()
        uri = f"file:{resolved}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        try:
            yield conn
        finally:
            conn.close()

    def upsert_company(self, ticker: str, cik: str, company_name: str, sector: str = "") -> None:
        now = datetime.now(UTC).isoformat()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO companies (ticker, cik, company_name, sector, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    cik=excluded.cik,
                    company_name=excluded.company_name,
                    sector=CASE WHEN excluded.sector != '' THEN excluded.sector ELSE companies.sector END,
                    updated_at=excluded.updated_at
                """,
                (ticker.upper(), cik.zfill(10), company_name, sector, now),
            )

    def upsert_facts(self, facts: list[NormalizedFact]) -> int:
        if not facts:
            return 0
        with self._write_conn() as conn:
            conn.executemany(
                """
                INSERT INTO financial_facts (
                    cik, ticker, company_name, metric, value, unit,
                    fiscal_year, fiscal_period, form_type, filed_date,
                    period_end, accession_number, raw_xbrl_tag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, metric, fiscal_year, fiscal_period) DO UPDATE SET
                    value=excluded.value,
                    unit=excluded.unit,
                    form_type=excluded.form_type,
                    filed_date=excluded.filed_date,
                    period_end=excluded.period_end,
                    accession_number=excluded.accession_number,
                    raw_xbrl_tag=excluded.raw_xbrl_tag
                """,
                [
                    (
                        f.cik,
                        f.ticker,
                        f.company_name,
                        f.metric,
                        f.value,
                        f.unit,
                        f.fiscal_year,
                        f.fiscal_period,
                        f.form_type,
                        f.filed_date,
                        f.period_end,
                        f.accession_number,
                        f.raw_xbrl_tag,
                    )
                    for f in facts
                ],
            )
        return len(facts)

    def upsert_chunks(self, chunks: list[FilingChunk]) -> int:
        if not chunks:
            return 0
        with self._write_conn() as conn:
            conn.executemany(
                """
                INSERT INTO filing_chunks (
                    chunk_id, doc_id, ticker, form_type, fiscal_year,
                    section, page_ref, text, token_estimate, chunking_strategy
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    text=excluded.text,
                    token_estimate=excluded.token_estimate
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.ticker,
                        c.form_type,
                        c.fiscal_year,
                        c.section,
                        c.page_ref,
                        c.text,
                        c.token_estimate,
                        c.chunking_strategy,
                    )
                    for c in chunks
                ],
            )
        return len(chunks)

    def save_agent_run(
        self,
        *,
        run_id: str,
        question: str,
        status: str,
        answer: str,
        citations: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        tokens_used: int,
        latency_ms: float,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_runs (
                    run_id, question, status, answer, citations_json,
                    trace_json, tokens_used, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    question,
                    status,
                    answer,
                    json.dumps(citations),
                    json.dumps(trace),
                    tokens_used,
                    latency_ms,
                    now,
                ),
            )

    def load_chunks(self, strategy: str = "hierarchical") -> list[dict[str, Any]]:
        with self.read_only_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM filing_chunks WHERE chunking_strategy = ? ORDER BY chunk_id",
                (strategy,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_summary_stats(self) -> dict[str, Any]:
        with self.read_only_conn() as conn:
            companies = conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
            facts = conn.execute("SELECT COUNT(*) FROM financial_facts").fetchone()[0]
            chunks_hier = conn.execute(
                "SELECT COUNT(*) FROM filing_chunks WHERE chunking_strategy = 'hierarchical'"
            ).fetchone()[0]
            chunks_fixed = conn.execute(
                "SELECT COUNT(*) FROM filing_chunks WHERE chunking_strategy = 'fixed'"
            ).fetchone()[0]
            runs = conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]
            tickers = [
                r[0] for r in conn.execute("SELECT ticker FROM companies ORDER BY ticker").fetchall()
            ]
        return {
            "companies": companies,
            "tickers": tickers,
            "financial_facts": facts,
            "chunks_hierarchical": chunks_hier,
            "chunks_fixed": chunks_fixed,
            "agent_runs": runs,
        }
