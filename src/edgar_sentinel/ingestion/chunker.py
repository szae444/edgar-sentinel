"""Fixed-size vs. hierarchical section-aware chunking for SEC filings."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FilingChunk:
    chunk_id: str
    doc_id: str
    ticker: str
    form_type: str
    fiscal_year: int
    section: str
    page_ref: str
    text: str
    token_estimate: int
    chunking_strategy: str


def estimate_tokens(text: str) -> int:
    """Fast whitespace/punctuation token estimator (~1.3x words for financial text)."""
    words = re.findall(r"\w+|[^\w\s]", text)
    return max(1, int(len(words) * 1.15))


def chunk_fixed_size(
    *,
    doc_id: str,
    ticker: str,
    form_type: str,
    fiscal_year: int,
    section: str,
    page_ref: str,
    text: str,
    max_words: int = 120,
    overlap_words: int = 20,
) -> list[FilingChunk]:
    """Naive fixed-window chunker used as ablation baseline (ignores sentence/section context)."""
    words = text.split()
    if not words:
        return []

    chunks: list[FilingChunk] = []
    step = max(1, max_words - overlap_words)
    for idx, start in enumerate(range(0, len(words), step)):
        segment = " ".join(words[start : start + max_words]).strip()
        if not segment:
            continue
        chunks.append(
            FilingChunk(
                chunk_id=f"{doc_id}::fixed::{idx}",
                doc_id=doc_id,
                ticker=ticker.upper(),
                form_type=form_type,
                fiscal_year=fiscal_year,
                section=section,
                page_ref=page_ref,
                text=segment,
                token_estimate=estimate_tokens(segment),
                chunking_strategy="fixed",
            )
        )
        if start + max_words >= len(words):
            break
    return chunks


def chunk_hierarchical(
    *,
    doc_id: str,
    ticker: str,
    form_type: str,
    fiscal_year: int,
    section: str,
    page_ref: str,
    text: str,
    max_words: int = 160,
) -> list[FilingChunk]:
    """Hierarchical section-aware chunker prepending filing & section breadcrumbs to each chunk."""
    header = f"[{ticker.upper()} {form_type} FY{fiscal_year} | {section} | {page_ref}]"
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []

    chunks: list[FilingChunk] = []
    buf: list[str] = []
    buf_words = 0
    idx = 0

    for sent in sentences:
        w = len(sent.split())
        if buf and buf_words + w > max_words:
            body = f"{header} " + " ".join(buf)
            chunks.append(
                FilingChunk(
                    chunk_id=f"{doc_id}::hier::{idx}",
                    doc_id=doc_id,
                    ticker=ticker.upper(),
                    form_type=form_type,
                    fiscal_year=fiscal_year,
                    section=section,
                    page_ref=page_ref,
                    text=body,
                    token_estimate=estimate_tokens(body),
                    chunking_strategy="hierarchical",
                )
            )
            idx += 1
            # Carry over last sentence for semantic continuity across boundary
            buf = [buf[-1], sent] if len(buf) > 1 else [sent]
            buf_words = sum(len(s.split()) for s in buf)
        else:
            buf.append(sent)
            buf_words += w

    if buf:
        body = f"{header} " + " ".join(buf)
        chunks.append(
            FilingChunk(
                chunk_id=f"{doc_id}::hier::{idx}",
                doc_id=doc_id,
                ticker=ticker.upper(),
                form_type=form_type,
                fiscal_year=fiscal_year,
                section=section,
                page_ref=page_ref,
                text=body,
                token_estimate=estimate_tokens(body),
                chunking_strategy="hierarchical",
            )
        )

    return chunks
