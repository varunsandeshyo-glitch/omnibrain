const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, AlignmentType, LevelFormat, PageBreak,
} = require("docx");

const PAGE = { width: 12240, height: 15840 }; // US Letter, DXA

const numbering = {
  config: [
    {
      reference: "bullets",
      levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 420, hanging: 260 } } } }],
    },
  ],
};

function h1(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 360, after: 160 } }); }
function h2(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 280, after: 120 } }); }
function p(text, opts = {}) {
  return new Paragraph({ spacing: { after: 160 }, children: [new TextRun({ text, ...opts })] });
}
function bullet(text) {
  return new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 },
    children: [new TextRun(text)] });
}
function code(text) {
  return new Paragraph({ spacing: { after: 160 },
    children: [new TextRun({ text, font: "Consolas", size: 19, color: "1a5276" })] });
}

function cell(text, { width, header = false, shade = null } = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: shade ? { type: ShadingType.CLEAR, fill: shade } : undefined,
    children: [new Paragraph({ children: [new TextRun({ text, bold: header, size: header ? 20 : 19 })] })],
  });
}

function table(headerRow, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headerRow.map((t, i) => cell(t, { width: widths[i], header: true, shade: "2C5F8A" })) }),
      ...rows.map(r => new TableRow({ children: r.map((t, i) => cell(String(t), { width: widths[i] })) })),
    ],
  });
}

function titlePage() {
  return [
    new Paragraph({ spacing: { before: 2000, after: 200 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "OmniBrain", bold: true, size: 64, color: "2C5F8A" })] }),
    new Paragraph({ spacing: { after: 400 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Agentic Multi-Modal RAG Orchestrator", size: 30, color: "444444" })] }),
    new Paragraph({ spacing: { after: 80 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Axlero Solutions Internship Program", size: 24 })] }),
    new Paragraph({ spacing: { after: 80 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Project 1 of 2 selected — Domain: Large Language Models (LLMs) & Agentic AI", size: 22, italics: true })] }),
    new Paragraph({ spacing: { after: 1600 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Project Report", size: 22 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Prepared by: ______________________________", size: 20 })] }),
    new Paragraph({ spacing: { after: 40 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Program: Data Science & Machine Learning (Intelleq Academy / Axlero Solutions)", size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Repository: <your GitHub repository URL>", size: 20 })] }),
    new Paragraph({ children: [new PageBreak()] }),
  ];
}

const doc = new Document({
  numbering,
  sections: [{
    properties: { page: { size: PAGE, margin: { top: 1080, bottom: 1080, left: 1260, right: 1260 } } },
    children: [
      ...titlePage(),

      h1("1. Executive Summary"),
      p("OmniBrain is an agentic, multi-modal Retrieval-Augmented Generation (RAG) system built for Axlero Solutions' internship program. It answers natural-language questions over a corporate financial document by routing each query to one of three specialist agents — a semantic document-search agent, a constrained Text-to-SQL agent against a market-data warehouse, and a vision agent that reads numbers off embedded charts — orchestrated by a LangGraph-style Supervisor node. Every answer is returned with page-level citations and a full agent “thought process” trace, and is checked by input and output guardrails before being shown to the user."),
      p("This implementation runs entirely offline: it was built and fully tested (49 automated tests, all passing) in a sandboxed environment with no outbound package-index access, so every AI-sounding component — embeddings, vector search, LLM reasoning, OCR-based vision — is a genuine, from-scratch, testable implementation built on lightweight, pre-installed libraries, sitting behind the same interface the specified production component (LangGraph, Qdrant, sentence-transformers/CLIP, GPT-4o, NeMo Guardrails, Langfuse) would use. docs/ARCHITECTURE.md documents the exact upgrade path for each one."),

      h1("2. Problem Statement & Use Case"),
      p("Standard Retrieval-Augmented Generation pipelines fail when source documents contain complex multi-modal data — financial tables, embedded charts, images — or when a query requires reasoning across more than one data modality at once. OmniBrain's target use case: a quantitative analyst feeds a corporate financial PDF into the system; a Supervisor agent dynamically routes each question — parsing tables and chart images, querying a vector database for semantic text, or querying historical market data via a Text-to-SQL agent — and the system synthesizes a cited, grounded answer, avoiding the hallucination risk of an ungrounded LLM."),

      h1("3. System Architecture"),
      p("The system is a directed graph of agent nodes sharing a single mutable state object, executed by a custom LangGraph-compatible StateGraph engine:"),
      code("Query → Input Guardrail → Supervisor → {SQL Agent | Search Agent | Vision Agent} → Synthesis + Output Guardrail → Cited Answer"),
      p("The Supervisor makes a two-stage routing decision: first, a cheap structural check for a recognizable ticker + numeric/date intent (routes to the SQL Agent); otherwise an LLM-classification call chooses between document search and vision analysis. The Search Agent implements a Self-RAG self-correction loop: if its first retrieval's relevance score falls below a threshold, it rewrites its own query (broadening with salient terms) and retries, up to a configured maximum, before giving up gracefully. Every routing decision and retry is logged into the response's thought-process trace for auditability."),

      h2("3.1 Core Modules"),
      ...[
        ["Ingestion Pipeline", "Parses PDFs (text, tables, embedded + rendered page images), chunks narrative text (with table-row text stripped out of the narrative index), embeds text and images, and indexes both into the vector store."],
        ["Text & Image Embedders", "TF-IDF + Truncated SVD for text (real semantic similarity via latent dimensions); HSV color histogram + HOG descriptor for images."],
        ["Vector Store", "A numpy cosine-similarity store mirroring Qdrant's collection/point/payload model, persisted to disk."],
        ["SQL Agent", "Constrained, whitelist-based Text-to-SQL: extracts ticker/date-range/aggregation from the query and maps onto parameterized SQL templates — no user text is ever string-interpolated into SQL."],
        ["Vision Agent", "Tesseract OCR + OpenCV contour analysis to read numeric labels and bar structure off chart images."],
        ["LLM Provider", "Pluggable interface: a deterministic local extractive/classification provider by default, or real OpenAI GPT-4o when an API key is configured — zero call-site changes either way."],
        ["Guardrails", "Input rail (blocklist for prompt-injection/unsafe content) and output rail (corpus-scope check via similarity threshold) — refuses rather than hallucinates when a query is out of scope."],
        ["Observability", "A local Langfuse-style trace logger: one span per agent-node execution, with latency and approximate token counts, viewable at /traces."],
      ].map(([t, d]) => bullet(`${t} — ${d}`)),

      h1("4. Week-Wise Implementation"),
      p("Mapped to the Axlero project brief's week-wise development plan:"),
      table(
        ["Week", "AI Engineering", "Full-Stack Integration"],
        [
          ["1", "Multi-modal ingestion pipeline; text + image embedders", "API scaffolding (Flask, documented FastAPI-equivalent); upload endpoint"],
          ["2", "Supervisor node + StateGraph orchestrator", "Chat UI rendering the agent's thought process + citations"],
          ["3", "Self-RAG self-correction loop", "Guardrails integrated into request/response flow"],
          ["Mid-Review", "Reasoning audit: Supervisor correctly routes SQL vs. vector search (tested)", "Vision check: OCR correctly reads chart values (tested)"],
          ["4", "Observability/tracing layer; SQL + vision agents finalized", "Citations link to exact page/source; Docker packaging"],
          ["Final Review", "Production-grade agentic reasoning over unstructured + structured data", "Resilient, guardrail-protected enterprise search tool"],
        ],
        [1400, 4300, 4300],
      ),

      h1("5. Testing & Quality Assurance"),
      p("The project ships 49 automated tests (Python's unittest, runnable via scripts/run_tests.sh) covering:"),
      ...[
        "Vector store correctness (ranking, persistence, empty/zero-vector edge cases)",
        "Ingestion pipeline (chunk/image counts, semantic retrieval relevance, idempotent re-ingestion)",
        "SQL agent safety (an explicit SQL-injection defense test) and correctness",
        "Guardrails (prompt-injection blocking, toxicity blocking, output scope refusal)",
        "The StateGraph engine itself (conditional routing, cycle detection, error handling)",
        "End-to-end agent routing (the brief's “reasoning audit”: proving SQL vs. search vs. vision routing decisions are correct) and the Flask API",
      ].map(bullet),
      p("All 49 tests pass from a clean checkout (verified via a from-scratch CI simulation: generate sample data → seed warehouse → run full suite). A GitHub Actions workflow (.github/workflows/ci.yml) runs this on every push/PR and builds the Docker image on main."),

      h1("6. Guardrails & Safety"),
      p("Two rails, both real and tested, not simulated: an input rail blocks prompt-injection and unsafe-keyword queries before any agent runs; an output rail computes the best retrieval similarity score and refuses to answer — rather than let the extractive/LLM step hallucinate — when a query's best match falls below a configured relevance floor and at least one document has been ingested. Both are configured declaratively in app/guardrails/rules.yaml, in the same spirit a NeMo Guardrails Colang config would be."),

      h1("7. Observability"),
      p("Every agent-node execution is traced: node name, latency, approximate token count, and any error, written to a local JSONL log and summarized on the /traces dashboard. This mirrors the Langfuse integration specified in the brief and upgrades to real Langfuse by setting two environment variables, with no code changes to any agent."),

      h1("8. Deployment"),
      p("A Dockerfile (docker/Dockerfile) builds a slim, non-root, health-checked container installing exactly the dependency set the tests exercise (requirements-offline.txt) plus the Tesseract OCR system package. docker-compose.yml wires it up with a persistent data volume and includes a commented-out real-Qdrant service for the production upgrade path. Note: Docker build was not executable inside the authoring sandbox (no Docker daemon available there) — build and run it in a normal environment before a live demo."),

      h1("9. Known Limitations"),
      ...[
        "No CLIP-style joint text/image embedding space — the Vision Agent is grounded via shared page metadata from a prior text search rather than true cross-modal retrieval.",
        "TF-IDF/SVD text embeddings are well-suited to a demo-scale corpus (tens of chunks); production-scale corpora should use the documented sentence-transformers swap.",
        "The local LLM provider is extractive (selects and stitches real retrieved sentences), not generative — it will not paraphrase or synthesize novel phrasing the way GPT-4o would.",
      ].map(bullet),
      p("Every limitation above has a documented, code-level upgrade path in docs/ARCHITECTURE.md."),

      h1("10. Compliance Notes (Axlero Project Execution Handbook v1.1)"),
      p("This codebase was generated in a single accelerated session to meet a same-day submission deadline, and its initial commit will not itself satisfy the Handbook's Mid Review (commits on ≥10 distinct days) or Final Review (commits on all 20 days) requirements — those are evaluated on real, continued GitHub activity from the point of submission onward. docs/WORK_DISTRIBUTION.md records this explicitly and lists concrete, genuine follow-on work (wiring up each production upgrade path, expanding the test suite, ingesting additional documents) suitable for spreading across the remaining review window. Commit history must not be backdated or fabricated."),

      h1("11. How to Run"),
      code("pip install -r requirements-offline.txt"),
      code("python3 scripts/generate_sample_data.py"),
      code("python3 -c \"from app.sql.seed_data import seed; seed(force=True)\""),
      code("python3 -m unittest discover -s tests -v"),
      code("python3 -m app.api.server   # open http://localhost:8000"),
      p("Docker: docker build -f docker/Dockerfile -t omnibrain:latest . && docker run -p 8000:8000 omnibrain:latest"),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(process.argv[2] || "PROJECT_REPORT.docx", buf);
  console.log("Report written.");
});
