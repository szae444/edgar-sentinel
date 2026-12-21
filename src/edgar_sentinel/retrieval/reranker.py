"""Cross-encoder reranker with explicit 512-token sliding-window truncation guard."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from edgar_sentinel.ingestion.chunker import estimate_tokens
from edgar_sentinel.retrieval.bm25 import tokenize_financial

ENTITY_IGNORE = frozenset(
    {
        "What", "How", "Why", "Which", "When", "Where", "Who", "Detail", "Compare",
        "GAAP", "SEC", "ITEM", "ASC", "DMA", "EU", "US", "AI", "GPU", "GPUs",
        "Form", "Item", "Note", "Services", "Data", "Center", "Country", "Group",
        "Phase", "III", "Intelligent", "Cloud", "Digital", "Markets", "Act",
    }
)


def _extract_ungrounded_entities(query: str, text: str) -> list[str]:
    """Detect proper nouns or explicit fiscal years in query absent from candidate text."""
    candidates = re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}\b", query)
    low_text = text.lower()
    missing: list[str] = []
    for ent in candidates:
        if ent in ENTITY_IGNORE:
            continue
        if ent.lower() not in low_text:
            missing.append(ent)
    return missing


@dataclass(frozen=True)
class RerankedResult:
    doc: dict[str, Any]
    rerank_score: float
    raw_score: float
    truncation_guarded: bool
    windows_evaluated: int


class TruncationGuardedReranker:
    """Reranks candidates while preventing silent 512-token truncation on long SEC passages."""

    def __init__(
        self,
        backend: str = "fastembed",
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        max_tokens: int = 512,
    ) -> None:
        self.requested_backend = backend
        self.active_backend = "heuristic"
        self.model_name = model_name
        self.max_tokens = max_tokens
        self._cross_encoder: Any = None

        if backend == "fastembed":
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._cross_encoder = TextCrossEncoder(model_name=model_name)
                self.active_backend = "fastembed"
            except Exception:
                self.active_backend = "heuristic"

    def _split_into_safe_windows(self, query: str, text: str) -> tuple[list[str], bool]:
        q_tokens = estimate_tokens(query)
        budget_tokens = max(64, self.max_tokens - q_tokens - 16)
        if estimate_tokens(text) <= budget_tokens:
            return [text], False

        # Slide by word budget (~0.85 words per token) with 20% overlap so tail facts aren't clipped
        words = text.split()
        win_words = max(48, int(budget_tokens * 0.85))
        step = max(24, int(win_words * 0.8))
        windows = [
            " ".join(words[i : i + win_words])
            for i in range(0, len(words), step)
        ]
        return windows, True

    def _score_pair_heuristic(self, query: str, window: str, doc: dict[str, Any]) -> float:
        """Deterministic calibrated overlap + entity-match scorer in [0, 1] for offline/CI runs."""
        q_tokens = set(tokenize_financial(query))
        if not q_tokens:
            return 0.0
        w_tokens = set(tokenize_financial(window))
        overlap = len(q_tokens & w_tokens)
        recall = overlap / len(q_tokens)

        # Boost exact ticker / section / accounting-code alignment
        ticker = doc.get("ticker", "").lower()
        entity_bonus = 0.18 if (ticker and ticker in q_tokens) else 0.0
        if ticker and any(t in q_tokens for t in ("aapl", "msft", "nvda", "amzn", "googl", "meta", "tsla")) and ticker not in q_tokens:
            # Explicit ticker mismatch penalty
            entity_bonus -= 0.30

        raw = max(0.0, min(1.0, 0.82 * recall + entity_bonus))
        missing = _extract_ungrounded_entities(query, window)
        if missing:
            raw *= 0.25
        return raw

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[RerankedResult]:
        if not candidates:
            return []

        results: list[RerankedResult] = []

        if self.active_backend == "fastembed" and self._cross_encoder is not None:
            flat_windows: list[str] = []
            doc_window_slices: list[tuple[int, int, bool]] = []
            for doc in candidates:
                windows, guarded = self._split_into_safe_windows(query, doc["text"])
                start = len(flat_windows)
                flat_windows.extend(windows)
                doc_window_slices.append((start, len(flat_windows), guarded))

            raw_scores = list(self._cross_encoder.rerank(query, flat_windows))
            for doc, (start, end, guarded) in zip(candidates, doc_window_slices):
                best_raw = max(float(s) for s in raw_scores[start:end])
                # Map logit to calibrated (0, 1) probability via sigmoid
                prob = 1.0 / (1.0 + math.exp(-best_raw))
                if _extract_ungrounded_entities(query, doc["text"]):
                    prob *= 0.35
                results.append(
                    RerankedResult(
                        doc=doc,
                        rerank_score=prob,
                        raw_score=best_raw,
                        truncation_guarded=guarded,
                        windows_evaluated=end - start,
                    )
                )
        else:
            for doc in candidates:
                windows, guarded = self._split_into_safe_windows(query, doc["text"])
                best = max(self._score_pair_heuristic(query, w, doc) for w in windows)
                results.append(
                    RerankedResult(
                        doc=doc,
                        rerank_score=best,
                        raw_score=best,
                        truncation_guarded=guarded,
                        windows_evaluated=len(windows),
                    )
                )

        results.sort(key=lambda r: r.rerank_score, reverse=True)
        return results[:top_k]
