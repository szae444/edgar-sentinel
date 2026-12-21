"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # SEC EDGAR API settings (SEC mandates descriptive User-Agent, <= 10 req/s)
    edgar_user_agent: str = "EdgarSentinel Research research@edgarsentinel.local"
    edgar_rate_limit_rps: float = 8.0  # Safe ceiling below SEC's 10 req/s limit
    edgar_timeout_seconds: float = 20.0

    # Storage paths
    edgar_db_path: Path = Path("data/processed/edgar_sentinel.db")
    edgar_cache_dir: Path = Path("data/raw")
    sample_data_path: Path = Path("data/sample/sample_filings.json")

    # Retrieval & refusal calibration
    retrieval_embedding_backend: str = "fastembed"  # fastembed | tfidf
    retrieval_embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_refusal_threshold: float = 0.28
    retrieval_max_rerank_tokens: int = 512
    retrieval_top_k_candidates: int = 30
    retrieval_top_k_final: int = 5

    # Optional OpenAI-compatible LLM backend (blank => local deterministic extractive mode)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "qwen3.8-27b"
    agent_max_token_budget: int = 6000
    agent_max_steps: int = 6

    # API & observability
    api_rate_limit_per_min: int = 60
    api_host: str = "127.0.0.1"
    api_port: int = 8000


settings = Settings()
