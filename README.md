# OmniBrain — Agentic Multi-Modal RAG Orchestrator

**Axlero Solutions internship project (Project 1 of 3) — Domain: Large Language Models (LLMs) & Agentic AI**

OmniBrain answers questions over a corporate financial PDF the way a quant
analyst would: it routes each query to the right specialist agent — a
vector-search agent over the document's narrative text, a constrained
Text-to-SQL agent over a market-data warehouse, or a vision agent that
reads numbers off embedded charts — synthesizes a cited answer, and
self-corrects when its first retrieval attempt comes back irrelevant.

> **Read this first:** this build runs entirely offline, with zero network
> calls and zero paid API keys, because it was authored in a sandbox with
> no package-index access. Every "AI-sounding" component (embeddings,
> vector search, LLM reasoning, vision) is a genuine, tested, from-scratch
> implementation — not a stub — built on pre-installed libraries
> (scikit-learn, OpenCV, Tesseract, Flask). Each one sits behind a clean
> interface with a documented one-line swap to the real production
> component (LangGraph, Qdrant, sentence-transformers/CLIP, GPT-4o).
> See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for exactly what's
> swapped and how to upgrade each piece.

## Quickstart

```bash
pip install -r requirements-offline.txt
# System dependency: Tesseract OCR (used by the Vision Agent)
#   Debian/Ubuntu: sudo apt-get install tesseract-ocr
#   macOS:         brew install tesseract

python3 scripts/generate_sample_data.py        # builds the demo financial PDF
python3 -c "from app.sql.seed_data import seed; seed(force=True)"  # seeds mock stock data

python3 -m unittest discover -s tests -v        # 49 tests, should all pass

python3 -m app.api.server                       # http://localhost:8000
```

Open `http://localhost:8000`, click one of the example questions in the
sidebar (or type your own), and OmniBrain will ingest the bundled sample
10-K-style memo on first query and answer with citations. Upload your own
PDF via the sidebar to query it instead.

### Docker

```bash
docker build -f docker/Dockerfile -t omnibrain:latest .
docker run -p 8000:8000 -v omnibrain-data:/app/data omnibrain:latest
# or: docker compose -f docker/docker-compose.yml up --build
```

## What it does

Given a financial PDF (narrative text + a data table + an embedded revenue
chart — see `data/sample_docs/`) and a natural-language question, a
**Supervisor** node decides which specialist agent should answer:

| Query | Route | Example |
|---|---|---|
| "What was the average closing price of OMNI in Q2 2025?" | **SQL Agent** | Parses ticker + date range + aggregation, runs a parameterized SELECT against a mock market-data warehouse |
| "What drove the Q4 2025 revenue acceleration?" | **Search Agent** | Semantic vector search over ingested document chunks, with a Self-RAG retry loop if the first pass scores below threshold |
| "Show me the chart of quarterly revenue and its values" | **Vision Agent** | OCRs the chart image on the most relevant page and reports the numbers it reads |

Every answer comes back with **citations** (exact page number / SQL query
/ chart image), an **agent thought-process log** (which node ran, why,
and what it found — the UI renders this as an expandable panel), and is
checked by two **guardrails**: an input rail (blocks prompt-injection /
unsafe keywords) and an output rail (refuses to answer, rather than
hallucinate, when the retrieved evidence doesn't actually relate to the
ingested documents).

An **Observability** page (`/traces`) shows a Langfuse-style trace log —
one span per agent-node execution, with latency and approximate token
counts — for every query the app has answered.

## Architecture

```
                         ┌────────────────────┐
   User query ─────────► │  Input Guardrail   │──blocked──► refusal
                         └─────────┬──────────┘
                                   │ allowed
                         ┌─────────▼──────────┐
                         │     Supervisor      │  (routes: sql | search | vision)
                         └───┬─────────┬───────┘
              ┌──────────────┘         │         └───────────────┐
              ▼                        ▼                         ▼
     ┌────────────────┐     ┌───────────────────┐      ┌──────────────────┐
     │   SQL Agent      │    │   Search Agent      │      │   Vision Agent    │
     │ (Text-to-SQL,    │    │ (vector search +    │◄────►│ (OCR + chart       │
     │  parameterized)  │    │  Self-RAG retry)     │      │  structure check)  │
     └────────┬────────┘     └─────────┬──────────┘      └────────┬─────────┘
              │  (fallback if no        │                          │
              │   ticker match)         │                          │
              └───────────►─────────────┤◄─────────────────────────┘
                                         ▼
                              ┌────────────────────┐
                              │  Synthesis + Output │
                              │      Guardrail       │────► cited answer
                              └────────────────────┘
```

Full module map, design rationale, and the **production upgrade path**
for every component are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Project layout

```
app/
  agents/        StateGraph engine + supervisor/search/sql/vision/synthesis nodes
  ingestion/      PDF parsing, chunking, the ingestion pipeline
  embeddings/     Text (TF-IDF+SVD) and image (color histogram+HOG) embedders
  vectorstore/    Local numpy cosine-similarity vector store ("QdrantLite")
  sql/            Mock market-data warehouse + safe Text-to-SQL agent
  vision/         OCR + bar-chart structural analysis
  llm/            LLMProvider interface: local heuristic + optional OpenAI
  guardrails/     Input/output safety rails
  observability/  Local trace logger ("Langfuse-lite")
  api/            Flask backend + page routes
frontend/         Chat UI + observability dashboard (Jinja2 + vanilla JS)
scripts/          Sample data generator, test runner
tests/            49 unit/integration tests (unittest)
docker/           Dockerfile + docker-compose.yml
docs/             Architecture notes, project report, work distribution doc
.github/workflows/ci.yml   Test + Docker build pipeline
```

## Week-wise delivery map (per the Axlero project brief)

| Week | Brief deliverable | Where it lives |
|---|---|---|
| 1 | Multi-modal ingestion + API scaffolding | `app/ingestion/`, `app/api/server.py` |
| 2 | Agentic architecture (Supervisor) + Chat UI | `app/agents/supervisor.py`, `frontend/` |
| 3 | Self-RAG self-correction loop + Guardrails | `app/agents/search_agent.py`, `app/guardrails/` |
| 4 | Evaluation/observability + citation UI polish | `app/observability/`, `frontend/templates/index.html` |

`docs/PROJECT_REPORT.docx` writes this up in full for submission, and
`docs/WORK_DISTRIBUTION.md` documents contribution (this was built by a
single team member, per the Axlero handbook's solo-worker provisions).

## Running the tests

```bash
bash scripts/run_tests.sh
# or directly:
python3 -m unittest discover -s tests -v
```

49 tests across ingestion, the vector store, the SQL agent (including an
explicit SQL-injection defense test), guardrails, the graph engine, agent
routing (an end-to-end "reasoning audit" — the Mid-Project Review
checkpoint from the brief), the Flask API, and the embedders/vision agent.

## Important: GitHub compliance is on you from here

Per the Axlero Project Execution Handbook, Mid/Final Review pass/fail is
based on **real commit activity in your own repository** — 10+ distinct
commit days before the Mid Review, all 20 days with at least one commit
before the Final Review. This codebase was generated in one sitting to get
you a complete, working submission by tonight's deadline, so **do not
backdate or fabricate commit history** — push this as your starting point,
then keep committing genuine incremental work (bug fixes, the real
Streamlit/production upgrades, more test coverage, etc.) across the actual
review window. See `docs/WORK_DISTRIBUTION.md` for a suggested breakdown
if you want to genuinely spread remaining polish work across the month.

## Known limitations (documented, not hidden)

- **No CLIP-style joint text/image embedding** — the image embedder can't
  be directly compared against a text query, so the Vision Agent is
  grounded via shared page metadata from a prior text search rather than
  true cross-modal retrieval. See "Upgrade Path" in `docs/ARCHITECTURE.md`.
- **TF-IDF/SVD embeddings, not a transformer** — very good for a bundled
  demo corpus of tens of chunks; production-scale corpora should switch to
  `sentence-transformers` (already wired as the swap point).
- **Local heuristic LLM, not GPT-4o** — extractive, not generative; it
  selects and stitches the most relevant retrieved sentences rather than
  paraphrasing. Set `OPENAI_API_KEY` in `.env` to use real GPT-4o instead.
