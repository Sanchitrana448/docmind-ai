from __future__ import annotations

import logging
import os
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .samples import SAMPLE_NAMES, get_sample
from .ocr import DocumentTooLarge, UnreadableDocument
from .pipeline import ProcessedDocument, process_document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("docmind")

app = FastAPI(
    title="DocMind AI",
    description="Multimodal document intelligence — OCR, classification, structured extraction with confidence scoring and human review.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Limits for the public demo, which anyone can reach without signing in.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_DOCS = int(os.getenv("MAX_DOCS", "200"))

# Oldest documents are dropped past MAX_DOCS so memory stays bounded.
DOCS: "OrderedDict[str, ProcessedDocument]" = OrderedDict()


def _store(doc: ProcessedDocument) -> None:
    DOCS[doc.id] = doc
    while len(DOCS) > MAX_DOCS:
        DOCS.popitem(last=False)
STATIC_DIR = Path(__file__).parent.parent / "frontend"


class ReviewRequest(BaseModel):
    field_name: str = Field(max_length=100)
    corrected_value: str = Field(max_length=1000)


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "processed_documents": len(DOCS)}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    # Read one byte past the limit so an oversized upload is rejected without
    # loading all of it into memory.
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(400, "Empty file")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    filename = (file.filename or "upload.txt")[:200]
    try:
        # OCR takes seconds of CPU; running it here would stall every other request.
        result = await run_in_threadpool(process_document, filename, content)
    except DocumentTooLarge as e:
        raise HTTPException(413, str(e))
    except UnreadableDocument as e:
        raise HTTPException(400, str(e))
    except Exception:
        # The details go to the server log; the client gets no internals.
        logger.exception("processing failed")
        raise HTTPException(500, "Processing failed on the server. The error has been logged.")
    _store(result)
    return asdict(result)


@app.get("/samples")
def list_samples():
    return SAMPLE_NAMES


@app.post("/samples/{name}")
def process_sample(name: str):
    """Process a built-in sample document (the receipt is a generated image, so it goes through OCR)."""
    try:
        filename, content = get_sample(name)
    except KeyError:
        raise HTTPException(404, f"Unknown sample. Choose from {SAMPLE_NAMES}")
    result = process_document(filename, content)
    _store(result)
    return asdict(result)


@app.get("/documents")
def list_documents():
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "doc_type": d.doc_type,
            "needs_review": d.needs_review,
            "created_at": d.created_at,
        }
        for d in DOCS.values()
    ]


@app.get("/documents/{doc_id}")
def get_document(doc_id: str):
    doc = DOCS.get(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return asdict(doc)


@app.post("/documents/{doc_id}/review")
def submit_review(doc_id: str, review: ReviewRequest):
    doc = DOCS.get(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    if not any(f["name"] == review.field_name for f in doc.fields):
        raise HTTPException(400, f"Unknown field '{review.field_name}' for this document")
    doc.corrections[review.field_name] = review.corrected_value
    for f in doc.fields:
        if f["name"] == review.field_name:
            f["value"] = review.corrected_value
            f["confidence"] = 1.0  # human-verified
    doc.needs_review = any(f["confidence"] < 0.55 for f in doc.fields) or bool(doc.validation_warnings)
    return asdict(doc)


@app.get("/", response_class=HTMLResponse)
def index_page():
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return html_path.read_text()
    return "<h1>DocMind AI</h1><p>Frontend not built. See /docs for API.</p>"
