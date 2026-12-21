"""Unified Hybrid RAG Engine supporting 4 ablation stages + calibrated refusal."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

from edgar_sentinel.config import settings
from edgar_sentinel.retrieval.bm25 import BM25PlusIndex
from edgar_sentinel.retrieval.dense import DenseVectorIndex
from edgar_sentinel.retrieval.reranker import TruncationGuardedReranker
from edgar_sentinel.storage.database import SentinelDatabase

RetrievalMode = Literal[
    "naive_dense",
    "hierarchical_dense",
    "hybrid_rrf",
    "hybrid_rerank_refusal",
]


@dataclass
class RetrievedPassage:
    chunk_id: str
    doc_id: str
    ticker: str
    form_type: str
    fiscal_year: int
    section: str
    page_ref: str
    text: str
    score: float
    truncation_guarded: bool = False

    def citation_tag(self) -> str:
        return f"[{self.doc_id}:{self.page_ref}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "ticker": self.ticker,
            "form_type": self.form_type,
            "fiscal_year": self.fiscal_year,
            "section": self.section,
            "page_ref": self.page_ref,
            "citation": self.citation_tag(),
            "score": round(self.score, 4),
            "truncation_guarded": self.truncation_guarded,
            "excerpt": self.text[:280],
        }


@dataclass
class RetrievalResponse:
    mode: RetrievalMode
    passages: list[RetrievedPassage]
    top_score: float
    refused: bool
    refusal_reason: str | None
    latency_ms: float
    embedding_backend: str
    reranker_backend: str


class HybridRetrievalEngine:
    """Combines BM25+ lexical search, dense vector search, RRF, cross-encoder rerank & refusal."""

    def __init__(
        self,
        db: SentinelDatabase,
        embedding_backend: str | None = None,
        refusal_threshold: float | None = None,
    ) -> None:
        self.db = db
        self.embedding_backend = embedding_backend or settings.retrieval_embedding_backend
        self.refusal_threshold = (
            refusal_threshold if refusal_threshold is not None else settings.retrieval_refusal_threshold
        )

        fixed_docs = self.db.load_chunks("fixed")
        hier_docs = self.db.load_chunks("hierarchical")

        self.dense_fixed = DenseVectorIndex(
            backend=self.embedding_backend,
            model_name=settings.retrieval_embedding_model,
        ).fit(fixed_docs)

        self.dense_hier = DenseVectorIndex(
            backend=self.embedding_backend,
            model_name=settings.retrieval_embedding_model,
        ).fit(hier_docs)

        self.bm25_hier = BM25PlusIndex().fit(hier_docs)

        self.reranker = TruncationGuardedReranker(
            backend=self.embedding_backend,
            model_name=settings.retrieval_reranker_model,
            max_tokens=settings.retrieval_max_rerank_tokens,
        )

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank_refusal",
        top_k: int = 5,
        ticker_filter: str | None = None,
        candidate_pool: int = 30,
        rrf_k: int = 60,
    ) -> RetrievalResponse:
        t0 = time.perf_counter()

        if mode == "naive_dense":
            hits = self.dense_fixed.search(query, top_k=top_k, ticker_filter=ticker_filter)
            passages = [_to_passage(d, s) for d, s in hits]
            top_score = passages[0].score if passages else 0.0
            return RetrievalResponse(
                mode=mode,
                passages=passages,
                top_score=top_score,
                refused=False,
                refusal_reason=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                embedding_backend=self.dense_fixed.active_backend,
                reranker_backend="none",
            )

        if mode == "hierarchical_dense":
            hits = self.dense_hier.search(query, top_k=top_k, ticker_filter=ticker_filter)
            passages = [_to_passage(d, s) for d, s in hits]
            top_score = passages[0].score if passages else 0.0
            return RetrievalResponse(
                mode=mode,
                passages=passages,
                top_score=top_score,
                refused=False,
                refusal_reason=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                embedding_backend=self.dense_hier.active_backend,
                reranker_backend="none",
            )

        # Merge dense + BM25+ candidates via Reciprocal Rank Fusion (RRF)
        dense_hits = self.dense_hier.search(query, top_k=candidate_pool, ticker_filter=ticker_filter)
        bm25_hits = self.bm25_hier.search(query, top_k=candidate_pool, ticker_filter=ticker_filter)

        rrf_scores: dict[str, float] = {}
        doc_by_id: dict[str, dict[str, Any]] = {}

        for rank, (doc, _) in enumerate(dense_hits, start=1):
            cid = doc["chunk_id"]
            doc_by_id[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

        for rank, (doc, _) in enumerate(bm25_hits, start=1):
            cid = doc["chunk_id"]
            doc_by_id[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

        merged_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:candidate_pool]

        if mode == "hybrid_rrf":
            passages = [_to_passage(doc_by_id[cid], rrf_scores[cid]) for cid in merged_ids[:top_k]]
            top_score = passages[0].score if passages else 0.0
            return RetrievalResponse(
                mode=mode,
                passages=passages,
                top_score=top_score,
                refused=False,
                refusal_reason=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                embedding_backend=self.dense_hier.active_backend,
                reranker_backend="none",
            )

        # Full production stack: Hybrid RRF -> Truncation-Guarded Cross-Encoder -> Calibrated Refusal
        candidate_docs = [doc_by_id[cid] for cid in merged_ids]
        reranked = self.reranker.rerank(query, candidate_docs, top_k=top_k)
        passages = [
            _to_passage(r.doc, r.rerank_score, truncation_guarded=r.truncation_guarded)
            for r in reranked
        ]
        top_score = passages[0].score if passages else 0.0

        refused = top_score < self.refusal_threshold
        reason = (
            f"Top reranker confidence ({top_score:.3f}) is below calibrated refusal "
            f"threshold ({self.refusal_threshold:.3f}). Refusing to speculate without SEC evidence."
            if refused
            else None
        )

        return RetrievalResponse(
            mode=mode,
            passages=[] if refused else passages,
            top_score=top_score,
            refused=refused,
            refusal_reason=reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            embedding_backend=self.dense_hier.active_backend,
            reranker_backend=self.reranker.active_backend,
        )


def _to_passage(
    doc: dict[str, Any],
    score: float,
    truncation_guarded: bool = False,
) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=doc["chunk_id"],
        doc_id=doc["doc_id"],
        ticker=doc["ticker"],
        form_type=doc["form_type"],
        fiscal_year=int(doc["fiscal_year"]),
        section=doc["section"],
        page_ref=doc["page_ref"],
        text=doc["text"],
        score=float(score),
        truncation_guarded=truncation_guarded,
    )
