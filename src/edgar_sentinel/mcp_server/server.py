"""FastMCP server exposing typed, read-only SEC EDGAR analytics tools over MCP."""

from __future__ import annotations

from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerBase
except ImportError:  # pragma: no cover - fallback for mcp<2
    from mcp.server.fastmcp import FastMCP as _MCPServerBase

from edgar_sentinel.config import settings
from edgar_sentinel.mcp_server.tools import (
    CompareCompaniesInput,
    FinancialQueryInput,
    ReadOnlySQLInput,
    SearchFilingsInput,
    SentinelToolbox,
)
from edgar_sentinel.retrieval.hybrid import HybridRetrievalEngine
from edgar_sentinel.storage.database import SentinelDatabase


def create_mcp_server(
    db: SentinelDatabase | None = None,
    retrieval_engine: HybridRetrievalEngine | None = None,
) -> _MCPServerBase:
    database = db or SentinelDatabase(settings.edgar_db_path)
    engine = retrieval_engine or HybridRetrievalEngine(database)
    toolbox = SentinelToolbox(database, engine)

    mcp = _MCPServerBase(
        name="edgar-sentinel-mcp",
        instructions=(
            "Read-only SEC EDGAR financial & regulatory research server. "
            "All database access is sandboxed with SQLite mode=ro and row caps."
        ),
    )

    @mcp.tool()
    def list_indexed_companies() -> dict[str, Any]:
        """List all SEC companies currently indexed in the local analytics store."""
        return toolbox.list_indexed_companies()

    @mcp.tool()
    def query_financial_metrics(
        ticker: str,
        metric: str | None = None,
        fiscal_year: int | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Query normalized US-GAAP XBRL metrics (revenue, net_income, rd_expense, etc.)."""
        req = FinancialQueryInput(
            ticker=ticker,
            metric=metric,
            fiscal_year=fiscal_year,
            limit=limit,
        )
        return toolbox.query_financial_metrics(req)

    @mcp.tool()
    def compare_companies(
        tickers: list[str],
        metric: str,
        fiscal_year: int | None = None,
    ) -> dict[str, Any]:
        """Compare a canonical financial metric across 2 to 6 SEC filers."""
        req = CompareCompaniesInput(
            tickers=tickers,
            metric=metric,
            fiscal_year=fiscal_year,
        )
        return toolbox.compare_companies(req)

    @mcp.tool()
    def search_filings(
        query: str,
        ticker: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run hybrid BM25+ + dense + cross-encoder search with calibrated refusal."""
        req = SearchFilingsInput(query=query, ticker=ticker, top_k=top_k)
        return toolbox.search_filings(req)

    @mcp.tool()
    def run_readonly_sql(sql: str, limit: int = 50) -> dict[str, Any]:
        """Run a strictly read-only SELECT query against normalized SEC tables."""
        req = ReadOnlySQLInput(sql=sql, limit=limit)
        return toolbox.run_readonly_sql(req)

    return mcp


def main() -> None:
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
