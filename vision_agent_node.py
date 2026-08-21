"""
Vision agent graph node.

Because this build's ImageEmbedder (color histogram + HOG, see
app/embeddings/image_embedder.py) is NOT a joint text/image embedding space
like CLIP, a text query cannot be directly compared against image vectors
for retrieval — that cross-modal capability is exactly what CLIP buys you
in the production stack. This build's honest substitute: ground the vision
step in the *text* retrieval that already ran (or a fresh one if needed),
then run the Vision Agent (OCR + bar-structure analysis) on the images that
live on the same page(s) as the most relevant text chunk. This is
documented as a known limitation in docs/ARCHITECTURE.md's "Upgrade Path"
section.
"""
from __future__ import annotations

from app.agents.search_agent import get_pipeline
from app.vision.vision_agent import VisionAgent

_vision_agent = VisionAgent()


def vision_node(state: dict) -> dict:
    pipeline = get_pipeline()
    notes = list(state.get("route_notes", []))

    retrieved = state.get("retrieved_chunks") or []
    if not retrieved:
        # Vision was routed to directly (supervisor saw explicit chart
        # keywords) without a prior search — run one now to locate the page.
        from app.agents.search_agent import search_node
        search_update = search_node(state)
        state = {**state, **search_update}
        retrieved = state.get("retrieved_chunks") or []

    if not retrieved:
        notes.append("Vision agent: no ingested documents to locate a chart image in.")
        return {"vision_result": None, "route_notes": notes,
                "retrieved_chunks": retrieved, "best_similarity": state.get("best_similarity", 0.0),
                "corpus_is_empty": state.get("corpus_is_empty", False)}

    top_doc_id = retrieved[0]["doc_id"]
    top_page = retrieved[0]["page_number"]

    candidate_images = [
        p for p in pipeline.image_store.all_payloads()
        if p["doc_id"] == top_doc_id and p["page_number"] == top_page
    ]
    if not candidate_images:
        notes.append(f"Vision agent: no images found on page {top_page} of the top-matching document.")
        return {"vision_result": None, "route_notes": notes,
                "retrieved_chunks": retrieved, "best_similarity": state.get("best_similarity", 0.0),
                "corpus_is_empty": state.get("corpus_is_empty", False)}

    # Prefer a rendered full-page image (most likely to contain the chart)
    target = next((c for c in candidate_images if c["source"] == "rendered"), candidate_images[0])
    reading = _vision_agent.analyze(target["thumbnail_path"])
    summary = _vision_agent.summarize(reading)
    notes.append(f"Vision agent analyzed page {top_page} image ({target['source']}): {summary}")

    return {
        "vision_result": {
            "page_number": top_page, "doc_id": top_doc_id,
            "thumbnail_path": target["thumbnail_path"],
            "ocr_text": reading.ocr_text, "numbers": reading.extracted_numbers,
            "summary": summary,
        },
        "route_notes": notes, "used_vision": True,
        "retrieved_chunks": retrieved, "best_similarity": state.get("best_similarity", 0.0),
        "corpus_is_empty": state.get("corpus_is_empty", False),
    }
