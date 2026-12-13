"""
Text extraction layer: native PDF text extraction when available (fast, 100%
accurate), OCR fallback via Tesseract for scanned/image documents.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import List

# The demo runs in 512 MB. OCR holds every rendered page in memory at 200 dpi
# (about 25 MB per A4 page), so cap pages and image size up front.
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "10"))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(25_000_000)))


class DocumentTooLarge(ValueError):
    pass


class UnreadableDocument(ValueError):
    """The upload is corrupt or not the format its name says. The user's problem, not a server fault."""


@dataclass
class Word:
    text: str
    confidence: float
    left: int
    top: int
    width: int
    height: int


@dataclass
class OCRResult:
    text: str
    words: List[Word]
    method: str  # "native_pdf" | "tesseract_ocr" | "plain_text"
    mean_confidence: float


def extract_from_pdf(content: bytes) -> OCRResult:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(content))
        page_count = len(reader.pages)
    except Exception:
        raise UnreadableDocument("Could not read this file as a PDF. It may be corrupt or password-protected.")
    if page_count > MAX_PDF_PAGES:
        raise DocumentTooLarge(f"PDF has {page_count} pages; the limit is {MAX_PDF_PAGES}.")
    native_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    if native_text.strip() and len(native_text.strip()) > 20:
        # Native text layer present — no OCR needed, 100% confidence.
        return OCRResult(text=native_text, words=[], method="native_pdf", mean_confidence=1.0)

    # No usable text layer -> rasterize pages and OCR them.
    try:
        from pdf2image import convert_from_bytes

        images = convert_from_bytes(content, dpi=200, last_page=MAX_PDF_PAGES)
    except Exception:
        raise UnreadableDocument("This PDF has no text layer and could not be rendered for OCR.")

    return _ocr_images(images)


def extract_from_image(content: bytes) -> OCRResult:
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(content))  # reads the header only, not the pixels
    except Exception:
        raise UnreadableDocument("Could not read this file as an image. It may be corrupt or in an unsupported format.")
    width, height = img.size
    if width * height > MAX_IMAGE_PIXELS:
        raise DocumentTooLarge(f"Image is {width}x{height} pixels; the limit is {MAX_IMAGE_PIXELS:,} pixels.")
    return _ocr_images([img])


def _ocr_images(images) -> OCRResult:
    import pytesseract

    all_text = []
    all_words: List[Word] = []
    confidences = []
    for img in images:
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        # Group words by Tesseract's (block, paragraph, line) so line breaks
        # survive. Joining the whole page with spaces made the merchant regex
        # run on into the next line ("CORNER CAFE Receipt No").
        lines: dict[tuple, List[str]] = {}
        for i in range(len(data["text"])):
            word = data["text"][i].strip()
            conf = float(data["conf"][i]) if str(data["conf"][i]).lstrip("-").isdigit() else -1.0
            if word:
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                lines.setdefault(key, []).append(word)
                if conf >= 0:
                    confidences.append(conf)
                    all_words.append(
                        Word(
                            text=word,
                            confidence=conf / 100.0,
                            left=data["left"][i],
                            top=data["top"][i],
                            width=data["width"][i],
                            height=data["height"][i],
                        )
                    )
        all_text.append("\n".join(" ".join(words) for words in lines.values()))

    mean_conf = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
    return OCRResult(text="\n".join(all_text), words=all_words, method="tesseract_ocr", mean_confidence=round(mean_conf, 3))


def extract_text(filename: str, content: bytes) -> OCRResult:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return extract_from_pdf(content)
    if lower.endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp")):
        return extract_from_image(content)
    # Plain text / markdown
    return OCRResult(text=content.decode("utf-8", errors="ignore"), words=[], method="plain_text", mean_confidence=1.0)
