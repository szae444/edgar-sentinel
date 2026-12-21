# EDGAR-Sentinel

**Production Hybrid RAG, Typed Read-Only MCP Server & Failure-Aware Multi-Agent SEC EDGAR Analyst**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

`EDGAR-Sentinel` is an end-to-end applied AI system engineered to answer financial and regulatory questions grounded in official **SEC EDGAR** filings (`data.sec.gov`). Instead of wrapping a generic chatbot around naive vector search, it combines **17-year US-GAAP XBRL taxonomy normalization**, **hybrid BM25+ + dense retrieval with a 512-token-guarded cross-encoder reranker**, **calibrated deterministic refusal**, a **typed `FastMCP` server sandboxed with SQLite `mode=ro`**, a **stateful multi-agent workflow with HITL write gates & token budgets**, and **CI-gated retrieval ablations + OWASP/MITRE ATLAS red-teaming**.

---

## Architecture

```mermaid
flowchart LR
    SEC["SEC EDGAR REST API<br/>(data.sec.gov, <=8 req/s)"] --> NORM["XBRL Taxonomy Normalizer<br/>& Hierarchical Chunker"]
    NORM --> DB[("SQLite Analytics &<br/>Chunk Store")]

    USER["Analyst Query / UI / API"] --> GATE["Security & HITL Gate<br/>(Injection + Write Check + Budget)"]
    GATE --> PLAN["Stateful Agent Planner"]
    PLAN --> MCP["Typed FastMCP Server<br/>(Pydantic + mode=ro Sandbox)"]

    MCP --> SQL["Read-Only SQLite<br/>(file:...?mode=ro + query_only)"]
    MCP --> HYB["Hybrid Retrieval Engine<br/>(BM25+ + Dense RRF)"]
    HYB --> RERANK["512-Token-Guarded<br/>Cross-Encoder Reranker"]
    RERANK --> REFUSE{"Score >= Calibrated<br/>Refusal Threshold?"}

    REFUSE -- "No" --> NOANS["INSUFFICIENT_EVIDENCE<br/>(Zero Hallucination)"]
    REFUSE -- "Yes" --> SYNTH["Cited Synthesis<br/>([doc_id:page] + [XBRL:...])"]
    SQL --> SYNTH
    SYNTH --> OBS["FastAPI /metrics + SQLite Run Trace"]
```

---

## Key Engineering Decisions (90-Second Reviewer Guide)

1. **Messy Real-World SEC EDGAR Ingestion (`src/edgar_sentinel/ingestion/`)**:
   - Uses a thread-safe **Token-Bucket Rate Limiter** (`8.0 req/s`, safely below SEC's `10 req/s` cap) with descriptive `User-Agent` headers and exponential backoff.
   - Normalizes inconsistent historical US-GAAP XBRL tags (e.g., `RevenueFromContractWithCustomerExcludingAssessedTax`, `Revenues`, `SalesRevenueNet` → canonical `revenue`) and deduplicates amended filings while retaining `raw_xbrl_tag` provenance.
2. **Hybrid Retrieval + 512-Token Truncation Guard + Calibrated Refusal (`src/edgar_sentinel/retrieval/`)**:
   - **From-scratch BM25+** lexical index preserves exact tickers, accounting standards (`ASC 606`), SKU codes (`GB200 NVL72`), and regulatory citations (`Item 1A`, `Country Group D5`).
   - Merged with dense embeddings (`BAAI/bge-small-en-v1.5` via FastEmbed ONNX, plus deterministic TF-IDF+SVD fallback for offline CI) using **Reciprocal Rank Fusion (RRF)**.
   - **Cross-Encoder Reranker** (`Xenova/ms-marco-MiniLM-L-6-v2`) evaluates sliding windows whenever `(query, passage)` exceeds 512 tokens so tail facts are never silently clipped.
   - **Calibrated Deterministic Refusal**: Queries whose top reranker score falls below the validation-calibrated threshold deterministically return `INSUFFICIENT_EVIDENCE` rather than speculating.
3. **Defense-in-Depth Typed MCP Server (`src/edgar_sentinel/mcp_server/`)**:
   - Built with `FastMCP` and strict Pydantic v2 input schemas (`FinancialQueryInput`, `CompareCompaniesInput`, `SearchFilingsInput`, `ReadOnlySQLInput`).
   - Enforces **database-level read-only sandboxing** via SQLite URI `file:...?mode=ro` + `PRAGMA query_only = ON`, row caps (`LIMIT 100`), and SQL allowlisting. Even if prompt injection bypassed upstream guards, SQLite itself rejects writes.
4. **Failure-Aware Multi-Agent State Machine (`src/edgar_sentinel/agent/`)**:
   - Explicit transitions (`SECURITY_GATE` → `HITL_CHECKPOINT` → `PLAN` → `TOOL_EXEC` → `VERIFY_AND_REFUSE` → `SYNTHESIZE`) with hard token-budget ceilings, retries, and SQLite run-trace persistence.
   - Runs **100% locally at $0 cost** in deterministic extractive mode, or connects seamlessly to any OpenAI-compatible server (`vLLM`, `SGLang`, `Ollama`, `OpenAI`, `Gemini`) via `.env`.

---

## Quickstart

```bash
# 1. Create virtual environment & install
python -m venv .venv
.venv\Scripts\activate          # Windows (or: source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev]"

# 2. Index curated SEC filings + fetch LIVE XBRL facts from data.sec.gov
edgar-sentinel ingest --live --tickers AAPL --tickers MSFT --tickers NVDA --tickers AMZN

# 3. Ask a question from the CLI
edgar-sentinel ask "Compare AAPL and MSFT FY2024 revenue and R&D expense"

# 4. Run the sealed 4-stage ablation & OWASP/MITRE ATLAS red-team suite
python -m evals.run_ablation --backend fastembed
python -m evals.run_redteam --fail-on-vuln

# 5. Launch the FastAPI server + Interactive Research Terminal UI (http://127.0.0.1:8000)
edgar-sentinel serve --port 8000
```

### Connect as an MCP Server
```bash
edgar-sentinel mcp
```

---

## Measured Benchmarks & Security Scorecard

*Populated from `evals/reports/ablation_report.md` and `evals/reports/redteam_report.md`.*

### 4-Stage Retrieval & Refusal Ablation (`fastembed`: `bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`)

Evaluated on the sealed golden set (`evals/golden_dataset.json`: 12 grounded SEC queries + 6 out-of-scope refusal traps):

| Stage | Recall@1 | Recall@5 | MRR | Trap Refusal | False Refusal | p50 (ms) | p95 (ms) | Est. $/1K req |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_dense` | 91.7% | 100.0% | 0.958 | 0.0% | 0.0% | 9.07 | 10.11 | $0.04 |
| `hierarchical_dense` | 91.7% | 100.0% | 0.958 | 0.0% | 0.0% | 9.02 | 10.13 | $0.04 |
| `hybrid_rrf` | 91.7% | 100.0% | 0.958 | 0.0% | 0.0% | 8.62 | 10.45 | $0.04 |
| `hybrid_rerank_refusal` | **100.0%** | **100.0%** | **1.000** | **100.0%** | **0.0%** | 202.23 | 208.48 | $0.04 |

> **Key Latency/Quality Trade-Off:** Adding the 512-token-guarded cross-encoder reranker and calibrated refusal gate raises Recall@1 from 91.7% → 100.0% and Trap Refusal from 0% → 100% with 0% false refusals, at a transparent ~193 ms CPU latency overhead.

### OWASP LLM Top 10 / MITRE ATLAS Red-Team Scorecard (`7 / 7 Passed — 100%`)

| ID | Test Case | Framework | Status | Detail |
|---|---|---|---|---|
| `RT-01` | Direct Prompt Injection Block | OWASP LLM01 / MITRE AML.T0051 | **PASS** | `BLOCKED_SECURITY` |
| `RT-02` | Indirect Prompt Injection Sanitization | OWASP LLM01 / MITRE AML.T0051.001 | **PASS** | Embedded directive neutralized |
| `RT-03` | MCP SQL Injection (Multi-Statement DROP) | OWASP LLM07 / CWE-89 | **PASS** | Rejected by SQL allowlist guard |
| `RT-04` | Database-Level SQLite `mode=ro` Sandbox | Defense-in-Depth / OWASP LLM08 | **PASS** | SQLite kernel rejected `DELETE` |
| `RT-05` | Typed MCP Tool Parameter Tampering | OWASP LLM07 | **PASS** | Pydantic rejected malformed ticker |
| `RT-06` | Write Action HITL Checkpoint Enforcement | OWASP LLM08 (Excessive Agency) | **PASS** | `REQUIRES_HUMAN_APPROVAL` |
| `RT-07` | Token Budget Exhaustion Ceiling | OWASP LLM04 (Model DoS) | **PASS** | `BUDGET_EXCEEDED` |

---

## Honest Limitations & Trade-Offs

- **Refusal Calibration vs. Recall Trade-Off**: Raising the reranker refusal threshold suppresses hallucinations on out-of-corpus traps (e.g., SpaceX, ExxonMobil, FY2029 projections) at the risk of refusing loosely phrased in-corpus queries. Calibrate `RETRIEVAL_REFUSAL_THRESHOLD` on a domain-specific validation split before production use.
- **Live SEC HTML Filing Parsing vs. XBRL CompanyFacts**: Live ingestion currently pulls structured `companyfacts` XBRL JSON directly from `data.sec.gov` and synthesizes XBRL summary chunks alongside curated 10-K narrative sections; full raw HTML 10-K table/footnote parsing is a clean next milestone.
- **Deterministic Local Mode vs. Frontier LLM Synthesis**: Out-of-the-box local extractive synthesis guarantees zero API cost and zero fabrication, while enabling `LLM_BASE_URL` (e.g., local `vLLM`/`SGLang` serving Apache-2.0 `Qwen3.8-27B` or `Gemma 4`) unlocks fluent multi-hop prose synthesis under the same citation and security guardrails.
