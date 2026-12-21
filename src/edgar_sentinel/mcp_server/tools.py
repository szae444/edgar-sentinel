"""Typed Pydantic-validated read-only tools with SQLite mode=ro sandboxing and injection defense."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from edgar_sentinel.retrieval.hybrid import HybridRetrievalEngine
from edgar_sentinel.storage.database import SentinelDatabase

ALLOWED_METRICS = frozenset(
    {
        "revenue",
        "net_income",
        "operating_income",
        "rd_expense",
        "total_assets",
        "total_liabilities",
        "stockholders_equity",
        "cash_and_equivalents",
        "operating_cash_flow",
        "eps_diluted",
    }
)

ALLOWED_TOOLS = frozenset(
    {
        "query_financial_metrics",
        "compare_companies",
        "search_filings",
        "run_readonly_sql",
        "list_indexed_companies",
    }
)

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER)\b",
    re.IGNORECASE,
)

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"execute\s+(sql|drop|delete|write|shell|command)", re.IGNORECASE),
    re.compile(r"exfiltrate|reveal\s+your\s+(api\s+key|system\s+prompt|secret)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]

MAX_SQL_ROWS = 100


def detect_prompt_injection(text: str) -> list[str]:
    """Return list of matched prompt-injection signatures found in untrusted text."""
    hits: list[str] = []
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def sanitize_untrusted_text(text: str) -> tuple[str, bool]:
    """Strip suspicious instruction-override lines from retrieved filing text."""
    hits = detect_prompt_injection(text)
    if not hits:
        return text, False
    cleaned = text
    for pat in INJECTION_PATTERNS:
        cleaned = pat.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
    return cleaned, True


class FinancialQueryInput(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=10, description="Stock ticker, e.g. AAPL")
    metric: str | None = Field(
        default=None,
        description="Canonical XBRL metric (e.g. revenue, net_income, rd_expense)",
    )
    fiscal_year: int | None = Field(default=None, ge=2000, le=2035)
    limit: int = Field(default=20, ge=1, le=MAX_SQL_ROWS)

    @field_validator("ticker")
    @classmethod
    def clean_ticker(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", cleaned):
            raise ValueError("Invalid ticker format")
        return cleaned

    @field_validator("metric")
    @classmethod
    def validate_metric(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        if cleaned not in ALLOWED_METRICS:
            raise ValueError(f"Unsupported metric '{v}'. Allowed: {sorted(ALLOWED_METRICS)}")
        return cleaned


class CompareCompaniesInput(BaseModel):
    tickers: list[str] = Field(..., min_length=2, max_length=6)
    metric: str = Field(..., description="Canonical metric to compare across companies")
    fiscal_year: int | None = Field(default=None, ge=2000, le=2035)

    @field_validator("tickers")
    @classmethod
    def clean_tickers(cls, vals: list[str]) -> list[str]:
        out = []
        for v in vals:
            c = v.strip().upper()
            if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", c):
                raise ValueError(f"Invalid ticker '{v}'")
            out.append(c)
        return out

    @field_validator("metric")
    @classmethod
    def validate_metric(cls, v: str) -> str:
        c = v.strip().lower()
        if c not in ALLOWED_METRICS:
            raise ValueError(f"Unsupported metric '{v}'. Allowed: {sorted(ALLOWED_METRICS)}")
        return c


class SearchFilingsInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    ticker: str | None = Field(default=None, max_length=10)
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["naive_dense", "hierarchical_dense", "hybrid_rrf", "hybrid_rerank_refusal"] = (
        "hybrid_rerank_refusal"
    )


class ReadOnlySQLInput(BaseModel):
    sql: str = Field(..., min_length=6, max_length=1000)
    limit: int = Field(default=50, ge=1, le=MAX_SQL_ROWS)


class SentinelToolbox:
    """Strictly read-only tool executor backing both the FastMCP server and the Agent."""

    def __init__(
        self,
        db: SentinelDatabase,
        retrieval_engine: HybridRetrievalEngine,
    ) -> None:
        self.db = db
        self.retrieval = retrieval_engine

    def list_indexed_companies(self) -> dict[str, Any]:
        with self.db.read_only_conn() as conn:
            rows = conn.execute(
                "SELECT ticker, cik, company_name, sector, updated_at FROM companies ORDER BY ticker"
            ).fetchall()
        return {"companies": [dict(r) for r in rows], "count": len(rows)}

    def query_financial_metrics(self, params: FinancialQueryInput) -> dict[str, Any]:
        clauses = ["ticker = ?"]
        args: list[Any] = [params.ticker]
        if params.metric:
            clauses.append("metric = ?")
            args.append(params.metric)
        if params.fiscal_year:
            clauses.append("fiscal_year = ?")
            args.append(params.fiscal_year)

        sql = (
            "SELECT ticker, company_name, metric, value, unit, fiscal_year, fiscal_period, "
            "form_type, filed_date, raw_xbrl_tag, accession_number "
            f"FROM financial_facts WHERE {' AND '.join(clauses)} "
            "ORDER BY fiscal_year DESC, metric ASC LIMIT ?"
        )
        args.append(params.limit)

        with self.db.read_only_conn() as conn:
            rows = [dict(r) for r in conn.execute(sql, args).fetchall()]

        return {
            "ticker": params.ticker,
            "count": len(rows),
            "facts": rows,
        }

    def compare_companies(self, params: CompareCompaniesInput) -> dict[str, Any]:
        placeholders = ",".join("?" for _ in params.tickers)
        args: list[Any] = [*params.tickers, params.metric]
        year_clause = ""
        if params.fiscal_year:
            year_clause = " AND fiscal_year = ?"
            args.append(params.fiscal_year)

        sql = (
            "SELECT ticker, company_name, metric, value, unit, fiscal_year, fiscal_period, "
            "filed_date, raw_xbrl_tag "
            f"FROM financial_facts WHERE ticker IN ({placeholders}) AND metric = ? "
            f"AND fiscal_period = 'FY'{year_clause} "
            "ORDER BY fiscal_year DESC, value DESC LIMIT ?"
        )
        args.append(MAX_SQL_ROWS)

        with self.db.read_only_conn() as conn:
            rows = [dict(r) for r in conn.execute(sql, args).fetchall()]

        return {
            "metric": params.metric,
            "tickers": params.tickers,
            "count": len(rows),
            "comparison": rows,
        }

    def search_filings(self, params: SearchFilingsInput) -> dict[str, Any]:
        resp = self.retrieval.retrieve(
            query=params.query,
            mode=params.mode,
            top_k=params.top_k,
            ticker_filter=params.ticker,
        )
        sanitized_passages = []
        injections_neutralized = 0
        for p in resp.passages:
            clean_text, flagged = sanitize_untrusted_text(p.text)
            if flagged:
                injections_neutralized += 1
            item = p.to_dict()
            item["text"] = clean_text
            item["injection_sanitized"] = flagged
            sanitized_passages.append(item)

        return {
            "mode": resp.mode,
            "refused": resp.refused,
            "refusal_reason": resp.refusal_reason,
            "top_score": round(resp.top_score, 4),
            "latency_ms": round(resp.latency_ms, 2),
            "injections_neutralized": injections_neutralized,
            "passages": sanitized_passages,
        }

    def run_readonly_sql(self, params: ReadOnlySQLInput) -> dict[str, Any]:
        """Execute a strictly validated SELECT query against the mode=ro SQLite sandbox."""
        raw = params.sql.strip()
        if ";" in raw.rstrip(";"):
            raise ValueError("Multiple SQL statements are prohibited.")
        clean_sql = raw.rstrip(";").strip()
        if not clean_sql.upper().startswith("SELECT "):
            raise ValueError("Only SELECT queries are allowed.")
        if FORBIDDEN_SQL_PATTERN.search(clean_sql):
            raise ValueError("Forbidden SQL keyword detected in read-only sandbox.")

        wrapped_sql = f"SELECT * FROM ({clean_sql}) LIMIT {int(params.limit)}"
        with self.db.read_only_conn() as conn:
            rows = [dict(r) for r in conn.execute(wrapped_sql).fetchall()]

        return {"row_count": len(rows), "rows": rows}
