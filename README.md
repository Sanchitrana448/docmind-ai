# DocMind AI

[![tests](https://github.com/Sanchitrana448/docmind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanchitrana448/docmind-ai/actions/workflows/ci.yml) [![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Live: https://docmind-ai-8uct.onrender.com  
*(free tier, so it may take ~50s to wake outside weekday daytime)*

**Try it in one click:** open the live demo and press a sample button. "Receipt image (real OCR)" generates a PNG and runs it through Tesseract.

Upload an invoice, CV, contract or receipt (PDF, scan, or plain text) and get structured fields back, each with its own confidence score and the snippet it came from.

## Screenshots

![DocMind flagging an invoice whose total amount was not found](docs/review-flag.png)
*"Invoice with a bad amount" sample: the missing total gets 0% confidence, the document is marked "needs review", and the field has an input for a human correction.*

![DocMind reading a receipt image with Tesseract OCR](docs/receipt-ocr.png)
*Real OCR on a generated receipt image (Tesseract, 94% OCR confidence). The weak merchant field (40%) is flagged for review rather than trusted.*

## Why the confidence scores matter

While testing this against a generated receipt image, Tesseract read `$24.50` as `$2450`. A dropped decimal point, which is one of the most common and most expensive OCR failures, because the output is still a perfectly valid-looking number.

The pipeline caught it. The money pattern requires two decimal places, so `$2450` does not match; the total comes back empty with confidence 0, `needs_review` is set, and the document is routed to the correction endpoint instead of being returned as clean data. `eval/run_eval.py` injects dropped-decimal totals into generated invoices to check this path stays covered. Posting the corrected value to `/documents/{id}/review` overwrote the field and bumped its confidence to 1.0 as human-verified.

That behaviour is the whole point of the project. Extraction accuracy is a solved-ish problem; knowing when you got it wrong is not. A pipeline that silently returns `$2450` is worse than one that refuses to answer.

## How it works

Text extraction picks a strategy per file:

- PDF with a text layer, use it directly. No OCR, instant, exact.
- PDF without one, rasterize at 200 DPI via Poppler, then OCR.
- Image, straight to Tesseract.
- Anything else, decode as UTF-8.

Then classification (keyword scoring across invoice / CV / contract / receipt / report / form), type-specific field extraction, validation, confidence scoring, and a review flag if anything looks off.

Confidence is per field, not per document. `email` extracted by regex scores 0.95; `merchant` guessed from the first line of a receipt scores 0.4, because that heuristic is genuinely weak and the score should say so.

## Running it

Needs Tesseract and Poppler on the system:

```bash
sudo apt-get install tesseract-ocr poppler-utils
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Docker already includes both:

```bash
docker build -t docmind .
docker run -p 8000:8000 docmind
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload and process |
| `GET` | `/documents` | List processed documents |
| `GET` | `/documents/{id}` | Full extraction result |
| `POST` | `/documents/{id}/review` | Submit a human correction |
| `GET` | `/samples` | List built-in sample documents |
| `POST` | `/samples/{name}` | Process a built-in sample (the receipt is a generated image, so it uses OCR) |
| `GET` | `/health` | Liveness |

The live demo is public and runs in 512 MB, so uploads are limited to 5 MB, PDFs to 10 pages and images to 25 million pixels (an oversized file gets a 413 before any OCR runs), and only the 200 most recent documents are kept. Each limit can be changed with an environment variable (`MAX_UPLOAD_BYTES`, `MAX_PDF_PAGES`, `MAX_IMAGE_PIXELS`, `MAX_DOCS`). OCR runs off the event loop, so one slow scan does not stall other requests.

## Review flag logic

A document gets `needs_review: true` if any of these hold:

- any field scored below 0.55
- a validator produced a warning (non-numeric amount, date with no digits)
- mean OCR confidence came in under 0.6 and the text came from Tesseract rather than a native text layer

That last condition only applies to OCR'd documents. A native PDF text layer is exact, so scoring it against an OCR confidence threshold would flag clean documents for no reason.

## Tests

```bash
pytest tests/ -v
```

Twenty-five tests covering classification (invoice, CV, and a gibberish input that should come back `unknown` with 0.0 confidence), field extraction for invoices and CVs, the end-to-end path on plain text, the low-confidence review flag firing when it should, and regressions for the bugs the eval found: the total taken from the Subtotal line, a missing total replaced by another amount, a dropped-decimal total, and the CV name field being validated as a date. Five more cover receipts: the total taken from the Total line rather than the Cash or Change due amounts printed after it, a receipt with no Total line going to review, and OCR keeping line breaks so the merchant name stops at the end of its own line. The last five cover the demo limits above a correction for a field the document doesn't have being refused, and corrupt uploads getting a plain 400 while unexpected failures return a 500 with no internal details.

## Evaluation

```
python eval/run_eval.py
```

Generates 35 documents with known ground truth (seeded), including receipt images degraded by downscaling and blur and receipts paid in cash (with Cash and Change due lines after the total), runs them through the real pipeline and writes [RESULTS.md](RESULTS.md). The number to read is the **silent error count**: wrong totals or dates that were not sent to review. CI runs it and fails if that is above zero. The documents are templated and synthetic, so treat accuracy as a floor on messiness, not a real-world estimate.

## Limitations

- Extractors are regex and heuristics, so they're brittle on unusual layouts. A layout-aware model (LayoutLM, Donut) is the real answer and is what I'd build next.
- No bounding-box output in the UI. The OCR layer already collects per-word boxes in `ocr.py`, they just aren't drawn.
- Everything is in memory, so processed documents don't survive a restart, and all visitors to the demo share one document list.
- Single-document, synchronous. Batch throughput would need a task queue.
- The date validator only checks that a date contains a digit. It is not a real date parser.

## Stack

Python, FastAPI, Tesseract via pytesseract, pdf2image/Poppler, pypdf, Pillow, Docker, pytest.
