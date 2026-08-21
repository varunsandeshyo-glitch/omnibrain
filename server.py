"""
OmniBrain backend.

Production target (see requirements.txt): FastAPI, per the project brief's
"API Scaffolding: Build a FastAPI backend to handle asynchronous document
uploads and querying" (Week 1) and "Chat UI: Build a Streamlit interface"
(Week 2).

This build's implementation: Flask (+ Jinja2, both pre-installed and
network-free in this sandbox). The route surface below is a 1:1 mirror of
what the FastAPI version would expose (`POST /api/documents`,
`POST /api/query`, `GET /api/health`, `GET /api/traces`) — migrating is a
matter of translating `@app.route` decorators to `@app.post`/`@app.get`
and swapping Jinja2-rendered pages for a Streamlit `st.chat_message` loop
calling the same JSON endpoints; no business logic changes, since all of
it already lives in `app/agents/`, `app/ingestion/`, etc., not in this
file.
"""
from __future__ import annotations

import os
import time
import traceback

from flask import Flask, jsonify, render_template, request, send_file

from app.agents.build_graph import get_compiled_graph
from app.agents.search_agent import get_pipeline
from app.agents.state import new_state
from app.config import FLASK_SECRET_KEY, UPLOADS_DIR
from app.llm import get_provider
from app.observability.tracer import get_tracer


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "templates"),
        static_folder=os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "static"),
    )
    app.config["SECRET_KEY"] = FLASK_SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB upload cap

    # ------------------------------------------------------------------
    @app.get("/")
    def index():
        pipeline = get_pipeline()
        return render_template(
            "index.html",
            doc_count=pipeline.text_store.count(),
            image_count=pipeline.image_store.count(),
            llm_provider=get_provider().name,
            is_empty=pipeline.is_empty(),
        )

    @app.get("/traces")
    def traces_page():
        tracer = get_tracer()
        return render_template("traces.html", spans=tracer.read_recent(100), summary=tracer.summary())

    # --- JSON API ---------------------------------------------------------
    @app.get("/api/health")
    def health():
        pipeline = get_pipeline()
        return jsonify({
            "status": "ok",
            "text_chunks": pipeline.text_store.count(),
            "images": pipeline.image_store.count(),
            "llm_provider": get_provider().name,
        })

    @app.post("/api/documents")
    def upload_document():
        if "file" not in request.files:
            return jsonify({"error": "No file part named 'file' in request"}), 400
        f = request.files["file"]
        if not f.filename:
            return jsonify({"error": "Empty filename"}), 400
        if not f.filename.lower().endswith(".pdf"):
            return jsonify({"error": "Only .pdf files are supported"}), 400

        safe_name = os.path.basename(f.filename)
        dest = os.path.join(str(UPLOADS_DIR), safe_name)
        f.save(dest)

        try:
            pipeline = get_pipeline()
            result = pipeline.ingest_pdf(dest)
        except Exception as e:
            app.logger.error("Ingestion failed: %s\n%s", e, traceback.format_exc())
            return jsonify({"error": f"Ingestion failed: {e}"}), 500

        return jsonify({
            "doc_id": result.doc_id, "n_pages": result.n_pages,
            "n_text_chunks": result.n_text_chunks, "n_images": result.n_images,
        })

    @app.post("/api/query")
    def query():
        payload = request.get_json(silent=True) or {}
        q = (payload.get("query") or "").strip()
        if not q:
            return jsonify({"error": "Field 'query' is required and must be non-empty"}), 400

        graph = get_compiled_graph()
        started = time.time()
        try:
            state = new_state(q)
            out = graph.invoke(state)
        except Exception as e:
            app.logger.error("Graph invocation failed: %s\n%s", e, traceback.format_exc())
            return jsonify({"error": f"Query failed: {e}"}), 500
        latency_ms = round((time.time() - started) * 1000, 1)

        return jsonify({
            "answer": out.get("answer", ""),
            "route": out.get("route", ""),
            "citations": out.get("citations", []),
            "thought_process": out.get("thought_process", []),
            "trace_path": out.get("__trace__", []),
            "trace_id": out.get("__trace_id__"),
            "self_rag_attempts": out.get("self_rag_attempts", 0),
            "best_similarity": round(out.get("best_similarity", 0.0), 4),
            "latency_ms": latency_ms,
        })

    @app.get("/api/traces")
    def api_traces():
        tracer = get_tracer()
        return jsonify({"summary": tracer.summary(), "spans": tracer.read_recent(200)})

    @app.get("/api/citation-image/<path:filename>")
    def citation_image(filename: str):
        # filename is a full path we stored ourselves (thumbnail_path) —
        # constrain lookups to the uploads directory to avoid path traversal.
        safe_path = os.path.join(str(UPLOADS_DIR), "thumbnails", os.path.basename(filename))
        if not os.path.exists(safe_path):
            return jsonify({"error": "not found"}), 404
        return send_file(safe_path, mimetype="image/jpeg")

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("APP_ENV") == "development")
