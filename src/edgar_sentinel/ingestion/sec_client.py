"""Official SEC EDGAR REST API client (data.sec.gov) + sample/live ingestion pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from edgar_sentinel.config import settings
from edgar_sentinel.ingestion.chunker import chunk_fixed_size, chunk_hierarchical
from edgar_sentinel.ingestion.rate_limiter import TokenBucketRateLimiter
from edgar_sentinel.ingestion.xbrl_normalizer import NormalizedFact, normalize_company_facts
from edgar_sentinel.storage.database import SentinelDatabase

DEFAULT_CIK_MAP: dict[str, tuple[str, str, str]] = {
    "AAPL": ("0000320193", "Apple Inc.", "Technology"),
    "MSFT": ("0000789019", "Microsoft Corporation", "Technology"),
    "NVDA": ("0001045810", "NVIDIA Corporation", "Semiconductors"),
    "AMZN": ("0001018724", "Amazon.com, Inc.", "Consumer & Cloud"),
    "GOOGL": ("0001652044", "Alphabet Inc.", "Technology"),
    "META": ("0001326801", "Meta Platforms, Inc.", "Technology"),
    "TSLA": ("0001318605", "Tesla, Inc.", "Automotive & Energy"),
    "JPM": ("0000019617", "JPMorgan Chase & Co.", "Financials"),
}


class SecEdgarClient:
    """Rate-limited SEC EDGAR client adhering strictly to SEC fair-access rules."""

    BASE_DATA_URL = "https://data.sec.gov"

    def __init__(
        self,
        user_agent: str | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        cache_dir: Path | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.user_agent = user_agent or settings.edgar_user_agent
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter(
            rate_per_second=settings.edgar_rate_limit_rps
        )
        self.cache_dir = Path(cache_dir or settings.edgar_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout_seconds or settings.edgar_timeout_seconds

    def _get_json(self, url: str, cache_name: str, use_cache: bool = True) -> dict[str, Any]:
        cache_file = self.cache_dir / cache_name
        if use_cache and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        headers = {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json",
        }
        last_exc: Exception | None = None
        for attempt in range(4):
            self.rate_limiter.acquire()
            try:
                with httpx.Client(timeout=self.timeout, headers=headers) as client:
                    resp = client.get(url)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(0.5 * (2**attempt))
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    cache_file.write_text(json.dumps(payload), encoding="utf-8")
                    return payload
            except Exception as exc:
                last_exc = exc
                time.sleep(0.5 * (2**attempt))

        raise RuntimeError(f"SEC EDGAR fetch failed for {url}: {last_exc}")

    def fetch_company_facts(self, cik: str, use_cache: bool = True) -> dict[str, Any]:
        padded = cik.zfill(10)
        url = f"{self.BASE_DATA_URL}/api/xbrl/companyfacts/CIK{padded}.json"
        return self._get_json(url, f"companyfacts_CIK{padded}.json", use_cache=use_cache)

    def fetch_submissions(self, cik: str, use_cache: bool = True) -> dict[str, Any]:
        padded = cik.zfill(10)
        url = f"{self.BASE_DATA_URL}/submissions/CIK{padded}.json"
        return self._get_json(url, f"submissions_CIK{padded}.json", use_cache=use_cache)


def ingest_sample_corpus(
    db: SentinelDatabase,
    sample_path: Path | None = None,
) -> dict[str, int]:
    """Load the deterministic curated SEC corpus (narratives + XBRL facts) into SQLite."""
    path = Path(sample_path or settings.sample_data_path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    companies_loaded = 0
    facts_to_insert: list[NormalizedFact] = []
    chunks_to_insert = []

    for comp in payload["companies"]:
        db.upsert_company(
            ticker=comp["ticker"],
            cik=comp["cik"],
            company_name=comp["company_name"],
            sector=comp.get("sector", ""),
        )
        companies_loaded += 1

    for f in payload["financial_facts"]:
        facts_to_insert.append(
            NormalizedFact(
                cik=f["cik"],
                ticker=f["ticker"],
                company_name=f["company_name"],
                metric=f["metric"],
                value=float(f["value"]),
                unit=f["unit"],
                fiscal_year=int(f["fiscal_year"]),
                fiscal_period=f["fiscal_period"],
                form_type=f["form_type"],
                filed_date=f["filed_date"],
                period_end=f["period_end"],
                accession_number=f["accession_number"],
                raw_xbrl_tag=f["raw_xbrl_tag"],
                tag_priority=0,
            )
        )

    for doc in payload["filing_sections"]:
        chunks_to_insert.extend(
            chunk_fixed_size(
                doc_id=doc["doc_id"],
                ticker=doc["ticker"],
                form_type=doc["form_type"],
                fiscal_year=int(doc["fiscal_year"]),
                section=doc["section"],
                page_ref=doc["page_ref"],
                text=doc["text"],
            )
        )
        chunks_to_insert.extend(
            chunk_hierarchical(
                doc_id=doc["doc_id"],
                ticker=doc["ticker"],
                form_type=doc["form_type"],
                fiscal_year=int(doc["fiscal_year"]),
                section=doc["section"],
                page_ref=doc["page_ref"],
                text=doc["text"],
            )
        )

    n_facts = db.upsert_facts(facts_to_insert)
    n_chunks = db.upsert_chunks(chunks_to_insert)
    return {
        "companies": companies_loaded,
        "facts": n_facts,
        "chunks": n_chunks,
    }


def ingest_live_sec_edgar(
    db: SentinelDatabase,
    tickers: list[str],
    min_fiscal_year: int = 2019,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Fetch live XBRL CompanyFacts & recent filing metadata from data.sec.gov."""
    client = SecEdgarClient()
    results: dict[str, Any] = {"tickers": [], "facts_inserted": 0, "chunks_inserted": 0, "errors": []}

    for raw_ticker in tickers:
        ticker = raw_ticker.upper().strip()
        if ticker not in DEFAULT_CIK_MAP:
            results["errors"].append(f"Unknown ticker {ticker} in local CIK map")
            continue

        cik, default_name, sector = DEFAULT_CIK_MAP[ticker]
        try:
            facts_json = client.fetch_company_facts(cik, use_cache=use_cache)
            entity_name = str(facts_json.get("entityName") or default_name)
            db.upsert_company(ticker=ticker, cik=cik, company_name=entity_name, sector=sector)

            normalized = normalize_company_facts(
                facts_json,
                ticker=ticker,
                min_fiscal_year=min_fiscal_year,
            )
            results["facts_inserted"] += db.upsert_facts(normalized)

            # Also synthesize a structured XBRL summary chunk per latest FY for retrieval grounding
            latest_fy_facts = [f for f in normalized if f.fiscal_period == "FY"]
            if latest_fy_facts:
                max_fy = max(f.fiscal_year for f in latest_fy_facts)
                fy_lines = [
                    f"{f.metric}={f.value:,.2f} {f.unit} (XBRL tag: {f.raw_xbrl_tag}, filed {f.filed_date})"
                    for f in latest_fy_facts
                    if f.fiscal_year == max_fy
                ]
                summary_text = (
                    f"SEC EDGAR Live XBRL Normalized Summary for {entity_name} ({ticker}, CIK {cik}) "
                    f"Fiscal Year {max_fy}: " + "; ".join(fy_lines) + "."
                )
                doc_id = f"{ticker}-10K-FY{max_fy}-XBRL-LIVE"
                hier = chunk_hierarchical(
                    doc_id=doc_id,
                    ticker=ticker,
                    form_type="10-K",
                    fiscal_year=max_fy,
                    section="Item 8 - Consolidated Financial Statements (XBRL Live)",
                    page_ref="XBRL-Summary",
                    text=summary_text,
                )
                fixed = chunk_fixed_size(
                    doc_id=doc_id,
                    ticker=ticker,
                    form_type="10-K",
                    fiscal_year=max_fy,
                    section="Item 8 - Consolidated Financial Statements (XBRL Live)",
                    page_ref="XBRL-Summary",
                    text=summary_text,
                )
                results["chunks_inserted"] += db.upsert_chunks(hier + fixed)

            results["tickers"].append(ticker)
        except Exception as exc:
            results["errors"].append(f"{ticker}: {exc}")

    return results
