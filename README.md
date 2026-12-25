# Multimodal Finance RAG

A question-answering API for finance PDFs. Upload a report, ask a question, and get a streamed
answer with page citations that were checked against the document text.

A LangGraph orchestrator routes each question to one or more specialist agents that run **in
parallel**: document search, chart reading with a vision model, two-document comparison, and live
stock prices through an MCP server. LLM calls fail over per call from OpenAI to Groq to a local
Ollama model, so the app keeps working through rate limits and without internet.

> Status: implemented, unit-tested in part, integration testing pending. See
> [Verification status](#verification-status). Design reasoning and trade-offs are in
> [docs/DESIGN.md](docs/DESIGN.md).

## What it demonstrates

- Parallel multi-agent orchestration with LangGraph `Send()` and per-agent failure isolation
- Hybrid retrieval: BM25 plus dense search, fused with Reciprocal Rank Fusion, optional reranker
- Multimodal question answering: page rendered to an image, read by a vision LLM
- Provider failover with structured-output and tool-calling variants per provider
- Citation verification against indexed page text
- MCP tool server (FastMCP) consumed through a tool loop
- Server-Sent Events: stage progress plus real token streaming
- Offline operation with Ollama for chat, vision and embeddings

## Architecture

```mermaid
flowchart TD
    U[Client] -->|POST /chat/stream| API[FastAPI + SSE]
    API --> LM[load_memory]
    LM --> R[route]
    R -->|Send| S[summary]
    R -->|Send| C[chart]
    R -->|Send| CMP[comparison]
    R -->|Send| ST[stock_price]
    S --> SY[synthesize]
    C --> SY
    CMP --> SY
    ST --> SY
    SY --> SM[save_memory]
    S --> VS[(Chroma + BM25)]
    C --> VS
    CMP --> VS
    ST --> MCP[FastMCP: yfinance / Tavily]
```

| Agent | Input | Method |
|---|---|---|
| `summary` | Document text | Hybrid retrieval, then an answer from the retrieved passages only |
| `chart` | Page image | Render the likely page (max 2) to PNG, ask the vision model |
| `comparison` | Two documents | Retrieve from both collections, compare side by side |
| `stock_price` | Live data | Tool loop (max 4 steps) over MCP tools |

## Key decisions at a glance

Full records with alternatives and revisit triggers are in [docs/DESIGN.md](docs/DESIGN.md).

| Decision | Chosen | Main alternative | What it costs |
|---|---|---|---|
| Orchestration | Parallel specialist agents | One RAG chain | A router call per turn; routing can be wrong |
| Retrieval | BM25 + dense, RRF fusion | Dense only | Two paths to maintain; BM25 index is in memory |
| Charts | Page image to vision LLM | OCR plus table extraction | Slow and costly; values not verifiable by text |
| LLM reliability | Per-call failover chain | Single provider | Up to about 40 s per hanging provider; quality drift not reported |
| Citations | Verify quotes after generation | Trust the model | Proves the quote exists, not that it supports the claim |
| Streaming | Stream answer, then extract citations | One structured call | One extra LLM call; citations arrive last |
| Stock tools | MCP server | In-process function | Subprocess start-up per tool call; yfinance is unofficial |
| State | SQLite memory and checkpoints | Postgres | Single node only |
| Chunking | Page-bounded, about 1000 characters | Structure-aware | Tables and cross-page text are split |

## Quick start

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), optionally [Ollama](https://ollama.com).

```bash
uv sync
cp .env.example .env     # add keys, or set LLM_FALLBACK_ORDER=ollama for offline use

# for local models
ollama pull qwen2.5:7b-instruct
ollama pull llama3.2-vision:11b
ollama pull nomic-embed-text

uv run uvicorn backend.app:app --reload     # run from the project root
```

Fully offline: set `LLM_FALLBACK_ORDER=ollama`, `VISION_FALLBACK_ORDER=ollama`,
`EMBEDDING_PROVIDER=ollama`.

## API

```bash
curl http://localhost:8000/health

curl -F "file=@report.pdf" http://localhost:8000/upload
# {"session_id":"<32 hex>","filename":"report.pdf","pages":120,"chunks":480,"warning":null}

curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"What was revenue growth and what does the margin chart show?","session_id":"<id>"}'
# add "session_id_b":"<second id>" to compare two documents
```

SSE events:

```
event: status   data: {"stage":"route","routes":["summary","chart"],"message":"Running in parallel: summary, chart"}
event: status   data: {"stage":"agent","agent":"summary","ok":true,...}
event: token    data: {"text":"Revenue grew "}
event: final    data: {"answer":"...","citations":[{"page":12,"quote":"...","source_session":"..."}],
                       "used_routes":["summary","chart"],"dropped_citations":1}
event: done     data: {}
```

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `LLM_FALLBACK_ORDER` | Text provider order | `openai,groq,ollama` |
| `VISION_FALLBACK_ORDER` | Vision provider order | `openai,groq,ollama` |
| `OPENAI_API_KEY`, `GROQ_API_KEY` | Cloud keys. A provider with no key is skipped. | unset |
| `TAVILY_API_KEY` | Enables `search_financial_news` | unset |
| `OLLAMA_BASE_URL`, `OLLAMA_TEXT_MODEL`, `OLLAMA_VISION_MODEL` | Local models | `localhost:11434`, `qwen2.5:7b-instruct`, `llama3.2-vision:11b` |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `OLLAMA_EMBED_MODEL` | Embeddings. Changing the model means re-indexing. | `bge`, `BAAI/bge-small-en-v1.5` |
| `RERANKER_MODEL` | Optional cross-encoder, for example `BAAI/bge-reranker-base` | empty (off) |

Chunk size, retrieval depth, upload limit and memory length are settings in
`src/settings/config.py`.

## Project layout

```
backend/app.py                    /health, /upload, /chat/stream
src/settings/config.py            settings and the LLM failover chain
src/core/embeddings.py            swappable embedder
src/core/pdf_processor.py         chunking and page rendering
src/core/vector_store.py          BM25 + Chroma, RRF, optional reranker
src/core/memory.py                SQLite conversation memory
src/core/citations.py             citation verification
src/models/schemas.py             Pydantic schemas
src/agents/                       orchestrator and the four worker agents
src/mcp_server/server.py          FastMCP tools
tests/                            pytest
docs/DESIGN.md                    architecture, decision records, failure modes, evaluation plan
```

## Testing

```bash
uv run pytest
```

Current tests cover the chunker and the citation verifier. Retrieval, the graph, the API and the
MCP server need integration tests with real models and documents.

## Verification status

| Area | Status |
|---|---|
| Chunking, citation verification | Unit tests passing |
| Retrieval, agents, graph, API, MCP server | Written, not yet run end to end |
| Evaluation (retrieval, answers, citations, routing, failover) | Planned in [docs/DESIGN.md](docs/DESIGN.md#9-evaluation-plan-planned-not-run) |

## Limitations

- No OCR. Scanned PDFs have no searchable text.
- No authentication or rate limiting. Do not expose the API publicly as it is.
- Document text is untrusted input to the model and there is no dedicated prompt-injection defence.
- Chart values come from a vision model and are not covered by citation checking.
- yfinance is an unofficial source. Do not use it for trading decisions.
- One node only: SQLite and local Chroma.
- No endpoint to delete an uploaded document.

## Roadmap

Provider and latency tracing, then the evaluation suite, then table-aware extraction, a
persistent MCP session, auth and rate limits, and a server vector database. The ordered list and
reasoning are in [docs/DESIGN.md](docs/DESIGN.md#11-known-weaknesses-and-roadmap).
