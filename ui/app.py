"""
ui/app.py
=========
Gradio 5 Blocks UI for the logistics RAG system.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

import gradio as gr
import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# API base URL — Smart routing for Local vs Hugging Face Spaces
# ---------------------------------------------------------------------------
if "SPACE_ID" in os.environ:
    # We are deployed on a Hugging Face Space (Docker exposes 7860)
    _DEFAULT_API_BASE = os.environ.get("API_BASE_URL", "http://127.0.0.1:7860/api")
else:
    # We are testing locally via Uvicorn
    _DEFAULT_API_BASE = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000/api")

_TOTAL_SHIPMENT_FIELDS = 11

def _post(url: str, **kwargs) -> Dict[str, Any]:
    try:
        resp = httpx.post(url, timeout=180, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc.response.text
        raise RuntimeError(f"API error {exc.response.status_code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"Request failed: {exc}") from exc


def _get(url: str) -> Dict[str, Any]:
    try:
        resp = httpx.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc


def _fmt_sources(sources: list) -> str:
    if not sources:
        return "_No sources returned._"
    lines = []
    for i, s in enumerate(sources, 1):
        fname = s.get("filename", "unknown")
        page  = s.get("page_number", "?")
        score = s.get("score", 0)
        snip  = s.get("snippet", "")
        lines.append(
            f"**[{i}] {fname}** — page {page} — score `{score:.3f}`\n"
            f"> {snip}"
        )
    return "\n\n".join(lines)


def handle_upload(file_obj, api_base: str) -> tuple[str, str]:
    if file_obj is None:
        return "⚠️ No file selected.", ""

    file_path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    if not file_path.exists():
        return f"⚠️ Temp file not found: {file_path}", ""

    try:
        with file_path.open("rb") as fh:
            result = _post(
                f"{api_base}/upload",
                files={"file": (file_path.name, fh, "application/octet-stream")},
                data={"collection_name": "logistics_rag"},
            )
    except RuntimeError as exc:
        return f"❌ Upload failed:\n\n{exc}", ""

    msg    = result.get("message", "")
    pages  = result.get("pages", "?")
    chunks = result.get("chunks", "?")
    src    = result.get("source_path", "")

    status_md = (
        f"✅ **{msg}**\n\n"
        f"- Pages parsed: **{pages}**\n"
        f"- Chunks indexed: **{chunks}**\n"
        f"- Stored at: `{src}`"
    )
    return status_md, json.dumps(result, indent=2)


def handle_ask(query: str, top_k: int, api_base: str) -> tuple[str, str, str]:
    if not query.strip():
        return "⚠️ Please enter a question.", "", ""

    try:
        result = _post(
            f"{api_base}/ask",
            json={"query": query, "top_k": int(top_k)},
        )
    except RuntimeError as exc:
        return f"❌ Error:\n\n{exc}", "", ""

    answer     = result.get("answer", "")
    confidence = result.get("confidence_display", "")
    guardrail  = result.get("guardrail_passed", True)
    sources    = result.get("sources", [])

    if not guardrail:
        answer = f"🚫 **Guardrail blocked** — low relevance\n\n{answer}"

    return answer, confidence, _fmt_sources(sources)


def handle_extract(file_obj, api_base: str) -> tuple[str, str]:
    if file_obj is None:
        return "⚠️ No file selected.", ""

    file_path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)

    try:
        with file_path.open("rb") as fh:
            upload_result = _post(
                f"{api_base}/upload",
                files={"file": (file_path.name, fh, "application/octet-stream")},
                data={"collection_name": "logistics_rag"},
            )
        source_path = upload_result.get("source_path", "")
    except RuntimeError as exc:
        return f"❌ Upload step failed:\n\n{exc}", ""

    try:
        result = _post(
            f"{api_base}/extract",
            json={"source_path": source_path},
        )
    except RuntimeError as exc:
        return f"❌ Extraction failed:\n\n{exc}", ""

    success      = result.get("success", False)
    completeness = result.get("completeness", 0.0)
    fields       = result.get("fields_extracted", [])
    data         = result.get("data", {})
    error        = result.get("error")

    icon = "✅" if success else "⚠️"
    lines = [
        f"{icon} **Extraction {'succeeded' if success else 'partial/failed'}**",
        f"- Completeness: **{completeness:.0%}** "
        f"({fields}/{_TOTAL_SHIPMENT_FIELDS} fields)",
        "",
        "### Extracted Fields",
        "| Field | Value |",
        "|---|---|",
    ]
    for field_name, value in (data or {}).items():
        if value is not None:
            lines.append(f"| `{field_name}` | {value} |")

    if error:
        lines += ["", f"**Error:** {error}"]

    fields_md = "\n".join(lines)
    return fields_md, json.dumps(result, indent=2)


def handle_stats(api_base: str) -> str:
    try:
        info = _get(f"{api_base}/stats")
        return (
            f"**Collection:** `{info.get('name')}`\n\n"
            f"**Indexed chunks:** {info.get('count', 0)}\n\n"
            f"**Index directory:** `{info.get('index_dir')}`"
        )
    except RuntimeError as exc:
        return f"❌ {exc}"


def build_ui(api_base_url: str = _DEFAULT_API_BASE) -> gr.Blocks:
    with gr.Blocks(
        title="Logistics RAG System",
        theme=gr.themes.Soft(),
        css="""
            .header-box {
                background: linear-gradient(135deg, #1a237e 0%, #0d47a1 100%);
                color: white;
                padding: 20px 28px;
                border-radius: 10px;
                margin-bottom: 8px;
            }
            .header-box h1 { margin: 0; font-size: 1.6rem; }
            .header-box p  { margin: 4px 0 0; opacity: 0.85; font-size: 0.95rem; }
            footer { display: none !important; }
        """,
    ) as demo:

        gr.HTML("""
            <div class="header-box">
                <h1>🚢 Logistics Document Intelligence</h1>
                <p>Upload logistics documents · Ask questions · Extract structured data</p>
            </div>
        """)

        with gr.Tabs():
            with gr.Tab("📂 Upload Documents"):
                gr.Markdown(
                    "Upload a **PDF, DOCX, or TXT** logistics document. "
                    "It will be parsed, chunked, embedded, and stored in the vector index."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        upload_file = gr.File(
                            label="Select document",
                            file_types=[".pdf", ".docx", ".txt", ".csv"],
                        )
                        upload_btn = gr.Button("📤 Upload & Index", variant="primary")
                        stats_btn  = gr.Button("📊 Refresh Index Stats", variant="secondary")
                        stats_out  = gr.Markdown(label="Index Stats")

                    with gr.Column(scale=2):
                        upload_status = gr.Markdown(label="Upload Status")
                        upload_json   = gr.Code(
                            label="Raw API response",
                            language="json",
                            interactive=False,
                        )

                upload_btn.click(
                    fn=lambda f: handle_upload(f, api_base_url),
                    inputs=[upload_file],
                    outputs=[upload_status, upload_json],
                )
                stats_btn.click(
                    fn=lambda: handle_stats(api_base_url),
                    inputs=[],
                    outputs=[stats_out],
                )

            with gr.Tab("💬 Ask Questions"):
                gr.Markdown(
                    "Ask any question about the **indexed documents**. "
                    "The system retrieves relevant chunks and generates a grounded answer."
                )
                with gr.Row():
                    query_box = gr.Textbox(
                        label="Your question",
                        placeholder="e.g. What is the gross weight on the Bill of Lading?",
                        lines=2,
                        scale=4,
                    )
                    top_k_slider = gr.Slider(
                        minimum=1, maximum=10, value=5, step=1,
                        label="Chunks to retrieve (top-k)",
                        scale=1,
                    )

                ask_btn = gr.Button("🔍 Ask", variant="primary")

                with gr.Row():
                    with gr.Column(scale=3):
                        answer_box = gr.Markdown(label="Answer")
                    with gr.Column(scale=1):
                        confidence_box = gr.Markdown(label="Confidence")

                sources_box = gr.Markdown(label="Sources")

                ask_btn.click(
                    fn=lambda q, k: handle_ask(q, k, api_base_url),
                    inputs=[query_box, top_k_slider],
                    outputs=[answer_box, confidence_box, sources_box],
                )
                query_box.submit(
                    fn=lambda q, k: handle_ask(q, k, api_base_url),
                    inputs=[query_box, top_k_slider],
                    outputs=[answer_box, confidence_box, sources_box],
                )

                gr.Examples(
                    examples=[
                        ["What is the gross weight of the shipment?"],
                        ["Who is the consignee?"],
                        ["What is the equipment type used?"],
                        ["What freight rate is mentioned?"],
                        ["What are the pickup and delivery dates?"],
                    ],
                    inputs=[query_box],
                )

            with gr.Tab("🔍 Extract Structured Data"):
                gr.Markdown(
                    "Upload a logistics document to extract structured shipment fields "
                    "(shipper, consignee, rate, weight, dates, etc.) using the LLM."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        extract_file = gr.File(
                            label="Select document to extract from",
                            file_types=[".pdf", ".docx", ".txt"],
                        )
                        extract_btn = gr.Button("⚡ Extract Fields", variant="primary")

                    with gr.Column(scale=2):
                        extract_fields_md = gr.Markdown(label="Extracted Fields")
                        extract_json      = gr.Code(
                            label="Raw extraction result",
                            language="json",
                            interactive=False,
                        )

                extract_btn.click(
                    fn=lambda f: handle_extract(f, api_base_url),
                    inputs=[extract_file],
                    outputs=[extract_fields_md, extract_json],
                )

        gr.Markdown(
            "_Powered by **all-MiniLM-L6-v2** (local embeddings) · "
            "**ChromaDB** (vector store) · "
            "**Mistral-7B-Instruct** via Hugging Face Inference API_",
            elem_id="footer-note",
        )

    return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=8000, share=False)