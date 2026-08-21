# OmniBrain — Architecture & Upgrade Path

## Why this document exists

The project brief (Axlero Solutions, Project 1 — "OmniBrain") specifies a
production stack: LangGraph, Qdrant, sentence-transformers/CLIP, GPT-4o,
NeMo Guardrails, Langfuse, FastAPI, Streamlit. This codebase was built in a
sandboxed environment with **no outbound package-index access** (`pip
install` cannot reach PyPI), so none of those packages could be installed.

Rather than fake the architecture with stub functions that return
hardcoded strings, every component was implemented for real using what was
actually available (Python 3.11 + Flask, scikit-learn, OpenCV,
scikit-image, Tesseract OCR, pdfplumber, pypdfium2, sqlite3, PyYAML,
reportlab — see `requirements-offline.txt`), behind the **exact interface**
the production component would expose. This document is the map of what
was swapped, why, and how to swap it back.

## Component-by-component

### 1. Agent orchestration: hand-rolled `StateGraph` vs. LangGraph

`app/agents/graph.py` implements `StateGraph`/`CompiledGraph` with the
same public surface as `langgraph.graph.StateGraph`: `add_node`,
`add_edge`, `add_conditional_edges`, `set_entry_point`, `compile()`
returning an object with `.invoke(state)`. Node functions are plain
`def node(state: dict) -> dict` functions — structurally identical to
LangGraph node functions.

**Upgrade:** `pip install langgraph langchain-core`, then in
`app/agents/build_graph.py` change:
```python
from app.agents.graph import END, StateGraph   # ← replace this import
# with:
from langgraph.graph import END, StateGraph
```
No node function in `supervisor.py` / `search_agent.py` / `sql_agent_node.py`
/ `vision_agent_node.py` / `synthesis_agent.py` needs to change.

### 2. Vector store: `LocalVectorStore` ("QdrantLite") vs. Qdrant

`app/vectorstore/local_store.py` is a numpy-backed cosine-similarity store
with Qdrant's core vocabulary (collections, points, payloads, upsert,
search). It persists to disk as JSON+NPY so data survives restarts, but is
single-process only (no concurrent-writer safety, no ANN index — brute
force cosine similarity, fine up to tens of thousands of vectors).

**Upgrade:** run `docker compose -f docker/docker-compose.yml up` with the
commented-out `qdrant` service enabled, `pip install qdrant-client`, set
`USE_QDRANT_SERVER=true` in `.env`, and implement
`app/vectorstore/qdrant_store.py` against the same `.upsert()`/`.search()`
signature used throughout `app/ingestion/pipeline.py` and
`app/agents/search_agent.py`.

### 3. Text embeddings: TF-IDF + Truncated SVD vs. sentence-transformers

`app/embeddings/text_embedder.py` fits a `TfidfVectorizer` + `TruncatedSVD`
("Latent Semantic Analysis") over the full ingested corpus on every
ingestion call. This gives real, non-keyword-only semantic similarity
(synonymy is captured via shared latent dimensions) without a downloaded
transformer checkpoint. It is refit on every ingest because TF-IDF's
vocabulary is corpus-dependent — cheap at this project's scale (tens to
low-thousands of chunks), not appropriate much beyond that.

**Upgrade:** `pip install sentence-transformers torch`, replace
`TextEmbedder` with a wrapper around
`SentenceTransformer("all-MiniLM-L6-v2").encode(...)`. The rest of the
codebase depends only on `.fit_corpus()` (can become a no-op),
`.embed()`, and `.dim` — no other file changes.

### 4. Image embeddings: color histogram + HOG vs. CLIP

`app/embeddings/image_embedder.py` concatenates an HSV color histogram
with a HOG (Histogram of Oriented Gradients) descriptor — captures palette
and shape/edge structure, computed via OpenCV + scikit-image, no network.

**Known limitation:** unlike CLIP, this is **not a joint text/image
embedding space** — a text query cannot be directly compared against these
image vectors for retrieval. `app/agents/vision_agent_node.py` works
around this by grounding the vision step in the text search that already
ran (same `doc_id`/`page_number`) rather than true cross-modal retrieval.

**Upgrade:** `pip install sentence-transformers`, use the
`clip-ViT-B-32` model for both text and image embedding into the *same*
vector store collection, enabling real text→image semantic search.

### 5. Vision reasoning: OCR + OpenCV vs. GPT-4o / LLaVA

`app/vision/vision_agent.py` runs Tesseract OCR over chart images to
extract printed numbers/labels, plus a lightweight OpenCV contour check
for bar-chart structure (relative bar heights). This is genuinely
functional for charts with on-bar value labels (as this project's sample
data generator produces) but cannot reason about charts with no printed
numbers, or answer open-ended visual questions.

**Upgrade:** `app/llm/openai_provider.py` already implements a real GPT-4o
Vision call (`describe_image`) via the OpenAI HTTP API — wire
`VisionAgent.analyze()` to call it instead of / in addition to OCR when
`OPENAI_API_KEY` is set.

### 6. LLM reasoning: TF-IDF extractive provider vs. GPT-4o

`app/llm/local_provider.py`'s `LocalHeuristicProvider` implements the two
primitives the app needs:
- `classify()` — cosine-similarity routing between labeled options (used
  by the Supervisor).
- `generate()` — two-stage **extractive** generation: rank evidence blocks
  by relevance to the question, then extract the most relevant sentences
  within the top block(s). It selects and stitches real retrieved text —
  it does not paraphrase or hallucinate, but it also cannot synthesize
  information that isn't already phrased close to the question.

**Upgrade:** set `OPENAI_API_KEY` in `.env`. `app/llm/__init__.py`'s
`get_provider()` automatically returns `OpenAIProvider`
(`app/llm/openai_provider.py`, implemented via `requests` against the
OpenAI HTTPS API) instead, with zero call-site changes anywhere else in
the app.

### 7. Guardrails: YAML rules vs. NeMo Guardrails

`app/guardrails/guard.py` implements the same two-rail shape a NeMo
Guardrails Colang config would: an input rail (blocklist match) and an
output rail (corpus-scope check via cosine similarity). `rules.yaml` is
written in the same declarative spirit NeMo Guardrails configs use.

**Upgrade:** `pip install nemoguardrails`, translate `rules.yaml`'s
blocklist/scope-policy into Colang flows, and call
`nemoguardrails.RailsConfig` from `guard.py`'s `check_input`/
`check_output_scope` instead of the current keyword/similarity checks.

### 8. Observability: local JSONL tracer vs. Langfuse

`app/observability/tracer.py`'s `LocalTracer` logs one JSON line per
graph-node execution (latency, approximate token count, route, errors) to
`data/traces/traces.jsonl`, viewable at `/traces`.

**Upgrade:** set `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` in `.env` —
`get_tracer()` automatically returns `LangfuseTracer`, which writes
locally **and** forwards each span to the real Langfuse SDK.

### 9. Web framework: Flask vs. FastAPI, and UI: Jinja2+JS vs. Streamlit

`app/api/server.py` exposes the same route surface a FastAPI app would
(`POST /api/documents`, `POST /api/query`, `GET /api/health`,
`GET /api/traces`) using Flask, since `fastapi` wasn't installable but
`Flask`/`Jinja2`/`Werkzeug` were pre-installed. All business logic lives in
`app/agents/`, `app/ingestion/`, etc — this file is routing glue only, so
porting to FastAPI is a decorator-and-import-name exercise, not a rewrite.

The chat UI (`frontend/templates/`, vanilla JS in `frontend/static/app.js`)
renders the same information a Streamlit `st.chat_message` loop would
(answer, route, citations, expandable thought-process), calling the same
JSON API a Streamlit app would call. No external CDN scripts are loaded
(the sandbox this was built in has no network access), so all CSS/JS is
self-hosted.

## Data flow (happy path: document search)

1. `POST /api/documents` → `IngestionPipeline.ingest_pdf()` →
   `pdf_parser.parse_pdf()` (pdfplumber + pypdfium2) → `chunker` (with
   `strip_tabular_lines()` cleanup, see below) → `TextEmbedder.fit_corpus()`
   over the whole corpus → `LocalVectorStore.replace_all()`.
2. `POST /api/query {"query": "..."}` → `build_graph().invoke(new_state(q))`:
   `guardrail_input` → `supervisor` (routes) → `search_agent` (embeds
   query, searches, Self-RAG retries on low relevance) →
   (optionally) `vision_agent` → `synthesis` (builds cited answer, runs
   output guardrail) → JSON response.

## A specific, worth-documenting bug fix

Early testing surfaced a real failure mode worth recording: a fully
out-of-vocabulary query (e.g. "What is the capital of France?") produces
an all-zero TF-IDF embedding. The vector store originally still returned
a "ranked" top-k for a zero query vector (all ties at score 0, in
insertion order) — and the Self-RAG query-rewrite step then harvested
keywords from that meaningless top hit, manufacturing a query that
spuriously matched the real corpus on retry, defeating the output
guardrail. Fixed in `LocalVectorStore.search()` (return no results for a
zero-norm query) and defensively in `search_agent._rewrite_query()` (only
harvest keywords from a hit that scored > 0). Both fixes have regression
tests in `tests/test_vectorstore.py` and are exercised end-to-end in
`tests/test_agent_routing.py::test_out_of_scope_query_is_refused_not_hallucinated`.

Similarly, naive PDF chunking mixed rendered-table numbers into narrative
text chunks (pdfplumber's `extract_text()` includes table cell text as
part of the page's running text, with no structural marker separating the
two). Fixed via `chunker.strip_tabular_lines()`, which drops lines that
are structurally table-row-shaped (≥3 whitespace-separated tokens, ≥half
of them numeric) from the narrative-text chunking pass — the complete,
correctly-shaped table is still captured separately via `chunk_table()`.
