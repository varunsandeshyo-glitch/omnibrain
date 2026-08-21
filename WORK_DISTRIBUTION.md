# Work Distribution Document — OmniBrain (Project 1)

**Per the Axlero Solutions Project Execution Handbook v1.1, §9, reminder
#10:** this document must be submitted before the Mid Review of Month 1.

## Team composition

Solo worker. Per Handbook §9, reminder #11: solo workers commit directly
to the `main` branch (no separate individual branch required).

| Name | Role | Contribution |
|---|---|---|
| (your name) | Team Lead / sole contributor | 100% — all modules below |

## Task allocation (mapped to the brief's week-wise plan)

| Week | AI Engineering track | Full-Stack Integration track | Status |
|---|---|---|---|
| 1 | Multi-modal ingestion pipeline (`app/ingestion/`), text+image embedders (`app/embeddings/`) | API scaffolding (`app/api/server.py`), upload endpoint | Done — initial build |
| 2 | Agentic architecture: Supervisor + StateGraph engine (`app/agents/`) | Chat UI rendering agent thought-process (`frontend/`) | Done — initial build |
| 3 | Self-RAG self-correction loop (`app/agents/search_agent.py`), guardrails (`app/guardrails/`) | Guardrail-aware UI states, citation rendering | Done — initial build |
| 4 | Observability/tracing (`app/observability/`), SQL agent + vision agent | UI polish, citations with page/source links, Docker packaging | Done — initial build |

## Important note on how this was actually built

This repository's initial commit was generated in a single accelerated
session to produce a complete, working, tested submission under a same-day
deadline — it does **not** represent four calendar weeks of incremental
GitHub activity. **The Axlero Handbook's Mid Review (commits on ≥10
distinct days in the 14 days prior) and Final Review (commits on all 20
days in the 20 days prior) requirements are evaluated on real commit
history in your repository, and must be satisfied with genuine, continued
work from here** — do not backdate commits to simulate this history; that
would misrepresent your engagement and is not something this document
should help with.

### Suggested real follow-on work to spread across the remaining review
### window (turns this from "one big commit" into genuine daily progress)

- Day-to-day: expand the sample corpus (ingest 2-3 more real/sample PDFs),
  add more test cases for edge cases you find, tune `RELEVANCE_THRESHOLD`
  and chunk sizing against your own documents.
- Wire up one real production component from `docs/ARCHITECTURE.md`'s
  upgrade path per session — e.g. one day: `sentence-transformers`
  embeddings; another day: real Qdrant via `docker-compose`; another day:
  GPT-4o via `OPENAI_API_KEY`. Each is a self-contained, demoable, GitHub-
  commit-worthy unit of work.
  and each swap point is called out explicitly.
- Add a small React or Streamlit alternative front-end if you want to
  match the brief's literal tech list, alongside (not necessarily
  replacing) the working Flask UI.
- Record short Loom/screen-capture clips of each week's "Project
  Clarification" checkpoint working, per the DSML Session Plan's
  Week-wise Implementation Breakdown.

## Individual fallback provisions (Handbook §5, §6)

Not applicable — solo contributor, no team-member unresponsiveness
scenario exists for this project.
