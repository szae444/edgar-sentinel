"""From-scratch BM25+ lexical retriever tuned for SEC filings, tickers, and accounting citations."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+)*")
STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with",
        "at", "by", "from", "as", "is", "are", "was", "were", "be", "been",
        "that", "this", "it", "its", "their", "our", "we", "they", "which",
        "what", "how", "did", "do", "does", "has", "have", "had",
    }
)


def tokenize_financial(text: str) -> list[str]:
    """Tokenize while preserving tickers, ASC-606/Item-1A citations, and numeric figures."""
    tokens = [t.lower() for t in TOKEN_PATTERN.findall(text)]
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25PlusIndex:
    """Pure-Python BM25+ implementation (Lv & Zhai 2011) with delta lower-bound smoothing."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, delta: float = 0.5) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.docs: list[dict[str, Any]] = []
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_dl: float = 0.0
        self.idf: dict[str, float] = {}

    def fit(self, docs: list[dict[str, Any]]) -> BM25PlusIndex:
        self.docs = list(docs)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for doc in self.docs:
            tokens = tokenize_financial(doc["text"])
            counts = Counter(tokens)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(self.docs)
        self.avg_dl = (sum(self.doc_lens) / n_docs) if n_docs else 1.0
        self.idf = {
            term: math.log(((n_docs + 1.0) / (freq + 0.5)) + 1.0)
            for term, freq in df.items()
        }
        return self

    def search(
        self,
        query: str,
        top_k: int = 20,
        ticker_filter: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        q_tokens = tokenize_financial(query)
        if not q_tokens or not self.docs:
            return []

        scored: list[tuple[dict[str, Any], float]] = []
        ticker_upper = ticker_filter.upper() if ticker_filter else None

        for doc, tf_map, dl in zip(self.docs, self.doc_freqs, self.doc_lens):
            if ticker_upper and doc.get("ticker", "").upper() != ticker_upper:
                continue

            score = 0.0
            norm = 1.0 - self.b + self.b * (dl / self.avg_dl)
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * norm
                score += idf * (((tf * (self.k1 + 1.0)) / denom) + self.delta)

            if score > 0.0:
                scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
