"""Production FastAPI service with rate limiting, Prometheus /metrics, and research UI."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from edgar_sentinel.agent.state_machine import SentinelAnalystAgent
from edgar_sentinel.config import settings
from edgar_sentinel.ingestion.sec_client import ingest_live_sec_edgar, ingest_sample_corpus
from edgar_sentinel.mcp_server.tools import SentinelToolbox
from edgar_sentinel.retrieval.hybrid import HybridRetrievalEngine
from edgar_sentinel.storage.database import SentinelDatabase

STATIC_DIR = Path(__file__).parent / "static"
REPORTS_DIR = Path("evals/reports")


class MetricsRegistry:
    """Lightweight Prometheus-compatible telemetry registry."""

    def __init__(self) -> None:
        self.requests_total = 0
        self.errors_total = 0
        self.refusals_total = 0
        self.security_blocks_total = 0
        self.tokens_total = 0
        self.latencies_ms: deque[float] = deque(maxlen=500)

    def record(self, *, status: str, latency_ms: float, tokens: int) -> None:
        self.requests_total += 1
        self.tokens_total += tokens
        self.latencies_ms.append(latency_ms)
        if status == "INSUFFICIENT_EVIDENCE":
            self.refusals_total += 1
        elif status in ("BLOCKED_SECURITY", "REQUIRES_HUMAN_APPROVAL", "BUDGET_EXCEEDED"):
            self.security_blocks_total += 1

    def to_prometheus(self) -> str:
        lats = sorted(self.latencies_ms)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[int(len(lats) * 0.95)] if lats else 0.0
        return "\n".join(
            [
                "# HELP edgar_sentinel_requests_total Total analyst queries processed",
                "# TYPE edgar_sentinel_requests_total counter",
                f"edgar_sentinel_requests_total {self.requests_total}",
                "# HELP edgar_sentinel_errors_total Total server errors",
                "# TYPE edgar_sentinel_errors_total counter",
                f"edgar_sentinel_errors_total {self.errors_total}",
                "# HELP edgar_sentinel_refusals_total Calibrated insufficient-evidence refusals",
                "# TYPE edgar_sentinel_refusals_total counter",
                f"edgar_sentinel_refusals_total {self.refusals_total}",
                "# HELP edgar_sentinel_security_blocks_total Prompt injection / HITL / budget blocks",
                "# TYPE edgar_sentinel_security_blocks_total counter",
                f"edgar_sentinel_security_blocks_total {self.security_blocks_total}",
                "# HELP edgar_sentinel_tokens_total Cumulative tokens accounted",
                "# TYPE edgar_sentinel_tokens_total counter",
                f"edgar_sentinel_tokens_total {self.tokens_total}",
                "# HELP edgar_sentinel_latency_p50_ms Rolling p50 latency in ms",
                "# TYPE edgar_sentinel_latency_p50_ms gauge",
                f"edgar_sentinel_latency_p50_ms {p50:.2f}",
                "# HELP edgar_sentinel_latency_p95_ms Rolling p95 latency in ms",
                "# TYPE edgar_sentinel_latency_p95_ms gauge",
                f"edgar_sentinel_latency_p95_ms {p95:.2f}",
                "",
            ]
        )


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    mode: Literal[
        "naive_dense",
        "hierarchical_dense",
        "hybrid_rrf",
        "hybrid_rerank_refusal",
    ] = "hybrid_rerank_refusal"


class LiveIngestRequest(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: ["AAPL", "MSFT", "NVDA"])
    min_fiscal_year: int = Field(default=2020, ge=2015, le=2026)


def create_app(
    db_path: Path | None = None,
    embedding_backend: str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="EDGAR-Sentinel",
        version="0.1.0",
        description="Hybrid RAG, Typed Read-Only MCP Server & Failure-Aware Multi-Agent SEC Analyst",
    )

    db = SentinelDatabase(db_path or settings.edgar_db_path)
    if db.get_summary_stats()["chunks_hierarchical"] == 0 and settings.sample_data_path.exists():
        ingest_sample_corpus(db)

    engine = HybridRetrievalEngine(db=db, embedding_backend=embedding_backend)
    toolbox = SentinelToolbox(db=db, retrieval_engine=engine)
    agent = SentinelAnalystAgent(db=db, toolbox=toolbox)
    metrics = MetricsRegistry()
    client_windows: dict[str, deque[float]] = {}

    def check_rate_limit(request: Request) -> None:
        host = request.client.host if request.client else "local"
        now = time.monotonic()
        win = client_windows.setdefault(host, deque())
        while win and now - win[0] > 60.0:
            win.popleft()
        if len(win) >= settings.api_rate_limit_per_min:
            raise HTTPException(status_code=429, detail="Rate limit exceeded (requests/min)")
        win.append(now)

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "embedding_backend": engine.dense_hier.active_backend,
            "reranker_backend": engine.reranker.active_backend,
            "refusal_threshold": engine.refusal_threshold,
            "stats": db.get_summary_stats(),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(metrics.to_prometheus())

    @app.get("/api/stats")
    def api_stats() -> dict[str, Any]:
        return {
            "db": db.get_summary_stats(),
            "embedding_backend": engine.dense_hier.active_backend,
            "reranker_backend": engine.reranker.active_backend,
            "refusal_threshold": engine.refusal_threshold,
        }

    @app.post("/api/query")
    def query_analyst(req: QueryRequest, request: Request) -> dict[str, Any]:
        check_rate_limit(request)
        try:
            res = agent.run(req.question, mode=req.mode)
            metrics.record(status=res.status, latency_ms=res.latency_ms, tokens=res.tokens_used)
            return res.to_dict()
        except Exception as exc:
            metrics.errors_total += 1
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/reports")
    def get_reports() -> dict[str, Any]:
        ablation_path = REPORTS_DIR / "ablation_report.json"
        redteam_path = REPORTS_DIR / "redteam_report.json"
        return {
            "ablation": json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else None,
            "redteam": json.loads(redteam_path.read_text(encoding="utf-8")) if redteam_path.exists() else None,
        }

    @app.post("/api/ingest/live")
    def trigger_live_ingest(req: LiveIngestRequest, request: Request) -> dict[str, Any]:
        check_rate_limit(request)
        return ingest_live_sec_edgar(
            db=db,
            tickers=req.tickers,
            min_fiscal_year=req.min_fiscal_year,
        )

    return app


app = create_app()
