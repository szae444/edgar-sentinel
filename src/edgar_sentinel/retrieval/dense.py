"""Dense semantic vector retriever supporting FastEmbed ONNX and deterministic TF-IDF/SVD."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


class DenseVectorIndex:
    """In-memory L2-normalized dense retriever with FastEmbed (ONNX) or TF-IDF+SVD backend."""

    def __init__(
        self,
        backend: str = "fastembed",
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.requested_backend = backend
        self.active_backend = backend
        self.model_name = model_name
        self.docs: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self._embedder: Any = None
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    def _init_fastembed(self) -> bool:
        try:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(model_name=self.model_name)
            self.active_backend = "fastembed"
            return True
        except Exception:
            self.active_backend = "tfidf"
            return False

    def fit(self, docs: list[dict[str, Any]]) -> DenseVectorIndex:
        self.docs = list(docs)
        if not self.docs:
            self.embeddings = np.zeros((0, 1), dtype=np.float32)
            return self

        texts = [d["text"] for d in self.docs]

        if self.requested_backend == "fastembed" and self._init_fastembed():
            vecs = list(self._embedder.embed(texts))
            mat = np.asarray(vecs, dtype=np.float32)
            self.embeddings = _l2_normalize(mat)
            return self

        # Deterministic offline dense fallback: TF-IDF + SVD semantic projection
        self.active_backend = "tfidf"
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=4096,
            sublinear_tf=True,
        )
        tfidf_mat = self._vectorizer.fit_transform(texts)
        n_components = min(64, max(2, min(tfidf_mat.shape) - 1))
        if tfidf_mat.shape[0] >= 3 and tfidf_mat.shape[1] >= 3:
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            dense = self._svd.fit_transform(tfidf_mat).astype(np.float32)
        else:
            self._svd = None
            dense = tfidf_mat.toarray().astype(np.float32)

        self.embeddings = _l2_normalize(dense)
        return self

    def _encode_query(self, query: str) -> np.ndarray:
        if self.active_backend == "fastembed" and self._embedder is not None:
            vec = next(iter(self._embedder.embed([query])))
            arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
            return _l2_normalize(arr)[0]

        assert self._vectorizer is not None
        q_tfidf = self._vectorizer.transform([query])
        if self._svd is not None:
            q_dense = self._svd.transform(q_tfidf).astype(np.float32)
        else:
            q_dense = q_tfidf.toarray().astype(np.float32)
        return _l2_normalize(q_dense)[0]

    def search(
        self,
        query: str,
        top_k: int = 20,
        ticker_filter: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        if not self.docs or self.embeddings is None:
            return []

        q_vec = self._encode_query(query)
        sims = self.embeddings @ q_vec
        ticker_upper = ticker_filter.upper() if ticker_filter else None

        scored: list[tuple[dict[str, Any], float]] = []
        for idx, doc in enumerate(self.docs):
            if ticker_upper and doc.get("ticker", "").upper() != ticker_upper:
                continue
            scored.append((doc, float(sims[idx])))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms
