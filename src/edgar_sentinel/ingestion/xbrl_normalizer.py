"""Normalize 17+ years of inconsistent US-GAAP XBRL tags into canonical financial facts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Priority-ordered XBRL tag aliases per canonical metric.
# Earlier tags take precedence when multiple tags report the same fiscal period.
CANONICAL_XBRL_MAP: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ),
    "net_income": (
        "NetIncomeLoss",
        "ProfitLoss",
    ),
    "operating_income": (
        "OperatingIncomeLoss",
    ),
    "rd_expense": (
        "ResearchAndDevelopmentExpense",
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    ),
    "total_assets": (
        "Assets",
    ),
    "total_liabilities": (
        "Liabilities",
    ),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "cash_and_equivalents": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
    ),
    "operating_cash_flow": (
        "NetCashProvidedByUsedInOperatingActivities",
    ),
    "eps_diluted": (
        "EarningsPerShareDiluted",
    ),
}

ALLOWED_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}
VALID_PERIODS = {"FY", "Q1", "Q2", "Q3", "Q4"}


@dataclass(frozen=True)
class NormalizedFact:
    cik: str
    ticker: str
    company_name: str
    metric: str
    value: float
    unit: str
    fiscal_year: int
    fiscal_period: str
    form_type: str
    filed_date: str
    period_end: str
    accession_number: str
    raw_xbrl_tag: str
    tag_priority: int


def normalize_company_facts(
    company_facts_json: dict[str, Any],
    ticker: str,
    min_fiscal_year: int = 2018,
) -> list[NormalizedFact]:
    """Extract and deduplicate canonical annual/quarterly metrics from SEC companyfacts JSON."""
    cik = str(company_facts_json.get("cik", "")).zfill(10)
    company_name = str(company_facts_json.get("entityName", ticker)).strip()
    us_gaap = company_facts_json.get("facts", {}).get("us-gaap", {})
    if not isinstance(us_gaap, dict):
        return []

    # Keyed by (metric, fiscal_year, fiscal_period) -> best NormalizedFact
    deduped: dict[tuple[str, int, str], NormalizedFact] = {}

    for canonical_metric, candidate_tags in CANONICAL_XBRL_MAP.items():
        for priority, raw_tag in enumerate(candidate_tags):
            tag_payload = us_gaap.get(raw_tag)
            if not tag_payload:
                continue

            units_dict = tag_payload.get("units", {})
            preferred_unit = "USD/shares" if canonical_metric == "eps_diluted" else "USD"
            entries = units_dict.get(preferred_unit) or []

            for item in entries:
                form = str(item.get("form", "")).strip()
                fp = str(item.get("fp", "")).strip()
                fy = item.get("fy")
                val = item.get("val")
                filed = str(item.get("filed", "")).strip()
                end = str(item.get("end", "")).strip()
                accn = str(item.get("accn", "")).strip()

                if form not in ALLOWED_FORMS or fp not in VALID_PERIODS:
                    continue
                if not isinstance(fy, int) or fy < min_fiscal_year:
                    continue
                if not isinstance(val, (int, float)):
                    continue

                # For FY income-statement items, prefer full-year ~365d duration over single-quarter
                # entries that sometimes carry fp="FY" in amended filings.
                frame = str(item.get("frame", ""))
                if fp == "FY" and "Q" in frame:
                    continue

                fact = NormalizedFact(
                    cik=cik,
                    ticker=ticker.upper(),
                    company_name=company_name,
                    metric=canonical_metric,
                    value=float(val),
                    unit=preferred_unit,
                    fiscal_year=fy,
                    fiscal_period=fp,
                    form_type=form,
                    filed_date=filed,
                    period_end=end,
                    accession_number=accn,
                    raw_xbrl_tag=raw_tag,
                    tag_priority=priority,
                )

                key = (canonical_metric, fy, fp)
                existing = deduped.get(key)
                if existing is None or _is_better_fact(fact, existing):
                    deduped[key] = fact

    return sorted(
        deduped.values(),
        key=lambda f: (f.ticker, f.fiscal_year, f.fiscal_period, f.metric),
    )


def _is_better_fact(candidate: NormalizedFact, current: NormalizedFact) -> bool:
    """Prefer higher-priority canonical tag, then latest period_end, then latest filed_date."""
    if candidate.tag_priority != current.tag_priority:
        return candidate.tag_priority < current.tag_priority
    if candidate.period_end != current.period_end:
        return candidate.period_end > current.period_end
    return candidate.filed_date > current.filed_date
