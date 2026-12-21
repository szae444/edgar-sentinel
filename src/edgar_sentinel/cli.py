"""Typer CLI entrypoint for EDGAR-Sentinel."""

from __future__ import annotations

import json

import typer
import uvicorn

from edgar_sentinel.agent.state_machine import SentinelAnalystAgent
from edgar_sentinel.config import settings
from edgar_sentinel.ingestion.sec_client import ingest_live_sec_edgar, ingest_sample_corpus
from edgar_sentinel.mcp_server.server import create_mcp_server
from edgar_sentinel.mcp_server.tools import SentinelToolbox
from edgar_sentinel.retrieval.hybrid import HybridRetrievalEngine
from edgar_sentinel.storage.database import SentinelDatabase

app = typer.Typer(help="EDGAR-Sentinel: Hybrid RAG, Typed MCP & Multi-Agent SEC Analyst.")


@app.command()
def ingest(
    live: bool = typer.Option(False, "--live", help="Fetch live XBRL facts from data.sec.gov"),
    tickers: list[str] = typer.Option(["AAPL", "MSFT", "NVDA", "AMZN"], "--tickers"),
    min_year: int = typer.Option(2019, "--min-year"),
) -> None:
    """Ingest curated SEC sample filings and optionally live SEC EDGAR XBRL facts."""
    db = SentinelDatabase(settings.edgar_db_path)
    sample_res = ingest_sample_corpus(db)
    typer.echo(f"Curated corpus indexed: {json.dumps(sample_res)}")

    if live:
        live_res = ingest_live_sec_edgar(db=db, tickers=tickers, min_fiscal_year=min_year)
        typer.echo(f"Live SEC EDGAR ingestion: {json.dumps(live_res)}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Financial or regulatory research question"),
    mode: str = typer.Option("hybrid_rerank_refusal", "--mode"),
    backend: str = typer.Option(settings.retrieval_embedding_backend, "--backend"),
) -> None:
    """Run the stateful analyst agent from the command line."""
    db = SentinelDatabase(settings.edgar_db_path)
    if db.get_summary_stats()["chunks_hierarchical"] == 0:
        ingest_sample_corpus(db)
    engine = HybridRetrievalEngine(db=db, embedding_backend=backend)
    toolbox = SentinelToolbox(db=db, retrieval_engine=engine)
    agent = SentinelAnalystAgent(db=db, toolbox=toolbox)
    res = agent.run(question, mode=mode)
    typer.echo(f"\n[{res.status}] ({res.latency_ms:.1f} ms | {res.tokens_used} tokens)\n")
    typer.echo(res.answer)


@app.command()
def serve(
    host: str = typer.Option(settings.api_host, "--host"),
    port: int = typer.Option(settings.api_port, "--port"),
) -> None:
    """Launch the FastAPI backend + interactive research terminal UI."""
    uvicorn.run("edgar_sentinel.api.app:app", host=host, port=port, reload=False)


@app.command()
def mcp() -> None:
    """Launch the typed read-only FastMCP server over stdio."""
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    app()
