"""Limits for the public demo: size, page count, image size and stored documents."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from app import main, ocr


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "DOCS", type(main.DOCS)())
    return TestClient(main.app)


def _blank_pdf(pages: int) -> bytes:
    from pypdf import PdfWriter

    w = PdfWriter()
    for _ in range(pages):
        w.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def _png(width: int, height: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (width, height), 255).save(buf, "PNG")
    return buf.getvalue()


def test_oversized_upload_returns_413(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    r = client.post("/documents", files={"file": ("big.txt", b"x" * 200)})
    assert r.status_code == 413
    assert client.get("/documents").json() == []


def test_pdf_over_page_limit_returns_413(client):
    pdf = _blank_pdf(ocr.MAX_PDF_PAGES + 1)
    r = client.post("/documents", files={"file": ("long.pdf", pdf)})
    assert r.status_code == 413
    assert "pages" in r.json()["detail"]


def test_huge_image_is_rejected_before_ocr(client, monkeypatch):
    monkeypatch.setattr(ocr, "MAX_IMAGE_PIXELS", 10_000)
    r = client.post("/documents", files={"file": ("scan.png", _png(200, 200))})
    assert r.status_code == 413
    assert "pixels" in r.json()["detail"]


def test_stored_documents_are_capped_oldest_first(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_DOCS", 2)
    ids = [client.post("/samples/invoice").json()["id"] for _ in range(3)]
    assert [d["id"] for d in client.get("/documents").json()] == ids[1:]
    assert client.get(f"/documents/{ids[0]}").status_code == 404


def test_review_rejects_unknown_field(client):
    doc = client.post("/samples/invoice-bad-amount").json()
    r = client.post(f"/documents/{doc['id']}/review", json={"field_name": "nope", "corrected_value": "1"})
    assert r.status_code == 400
    assert client.get(f"/documents/{doc['id']}").json()["corrections"] == {}


@pytest.mark.parametrize("name, data", [("bad.pdf", b"%PDF-1.4 not really a pdf"), ("bad.png", b"\x89PNG garbage")])
def test_corrupt_upload_is_a_clear_400_without_internals(client, name, data):
    r = client.post("/documents", files={"file": (name, data)})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "Could not read this file" in detail
    assert "BytesIO" not in detail and "Error" not in detail


def test_unexpected_failure_hides_internals(client, monkeypatch):
    def boom(*_):
        raise RuntimeError("secret internal path /srv/app")

    monkeypatch.setattr(main, "process_document", boom)
    r = client.post("/documents", files={"file": ("ok.txt", b"hello")})
    assert r.status_code == 500
    assert "secret" not in r.json()["detail"]
