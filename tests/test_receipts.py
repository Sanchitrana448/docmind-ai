"""Receipts: the total comes from the Total line, and OCR keeps line breaks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extractors import extract_receipt
from app.pipeline import process_document
from app.samples import RECEIPT_LINES, render_png

CASH_RECEIPT = "CORNER CAFE\nReceipt No: R-1\nDate: 14/11/2026\nTotal: $24.50\nCash: $30.00\nChange due: $5.50\n"


def _fields(fields):
    return {f.name: f for f in fields}


def test_receipt_total_ignores_cash_and_change_lines():
    total = _fields(extract_receipt(CASH_RECEIPT))["total_amount"]
    assert total.value == "$24.50"
    assert total.confidence >= 0.55


def test_receipt_total_ignores_subtotal():
    text = "SHOP\nSubtotal: $20.00\nTotal: $22.00\nCash: $25.00\n"
    assert _fields(extract_receipt(text))["total_amount"].value == "$22.00"


def test_receipt_without_total_label_goes_to_review():
    # No Total line: the last amount is only a guess, so it must score below the review threshold.
    doc = process_document("r.txt", b"SHOP\nReceipt\nCoffee $3.00\nCake $4.50\n")
    total = next(f for f in doc.fields if f["name"] == "total_amount")
    assert total["confidence"] < 0.55
    assert doc.needs_review


def test_ocr_keeps_line_breaks_so_merchant_stops_at_its_line():
    doc = process_document("receipt.png", render_png(RECEIPT_LINES))
    fields = {f["name"]: f["value"] for f in doc.fields}
    assert doc.ocr_method == "tesseract_ocr"
    assert fields["merchant"] == "CORNER CAFE"
    assert fields["total_amount"] == "$24.50"
    assert "\n" in doc.raw_text_preview


def test_cash_receipt_image_end_to_end():
    lines = ["CORNER CAFE", "Date: 14/11/2026", "Total: $24.50", "Cash: $30.00", "Change due: $5.50"]
    doc = process_document("r.png", render_png(lines))
    fields = {f["name"]: f["value"] for f in doc.fields}
    assert fields["total_amount"] == "$24.50"
