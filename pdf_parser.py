"""
PDF parsing: extract per-page text, tables, and embedded raster images from
a PDF using `pdfplumber` (text + tables) and `pypdfium2` (page rendering,
used as a robust fallback so every page always yields at least one image
even if the PDF has no embedded raster images — important for the Vision
Agent, which needs *something* to look at for chart-bearing pages).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image


@dataclass
class PageImage:
    page_number: int  # 1-indexed
    image: Image.Image
    source: str  # "embedded" | "rendered"
    index: int = 0


@dataclass
class ParsedPage:
    page_number: int  # 1-indexed
    text: str
    tables: list[list[list[str | None]]] = field(default_factory=list)
    images: list[PageImage] = field(default_factory=list)


@dataclass
class ParsedDocument:
    source_path: str
    pages: list[ParsedPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)


def _extract_embedded_images(pdf_path: str, page_number: int, page) -> list[PageImage]:
    """Best-effort extraction of embedded raster images via pdfplumber."""
    out: list[PageImage] = []
    try:
        for i, img_obj in enumerate(page.images):
            try:
                bbox = (img_obj["x0"], page.height - img_obj["y1"],
                        img_obj["x1"], page.height - img_obj["y0"])
                cropped = page.within_bbox(bbox).to_image(resolution=150)
                pil_img = cropped.original
                if pil_img.width < 20 or pil_img.height < 20:
                    continue
                out.append(PageImage(page_number=page_number, image=pil_img,
                                      source="embedded", index=i))
            except Exception:
                continue
    except Exception:
        pass
    return out


def _render_full_page(pdf_path: str, page_number: int) -> PageImage:
    """Render the whole page to an image via pypdfium2 (no external binary needed)."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        page = pdf[page_number - 1]
        bitmap = page.render(scale=2.0)
        pil_img = bitmap.to_pil()
    finally:
        pdf.close()
    return PageImage(page_number=page_number, image=pil_img, source="rendered", index=0)


def parse_pdf(pdf_path: str | Path, render_full_pages: bool = True) -> ParsedDocument:
    """
    Parse a PDF into per-page text, tables, and images.

    render_full_pages: if True, also render each page as a full-page image.
    This guarantees the Vision Agent always has a page-level image to run
    OCR / chart analysis on, even for charts drawn as vector graphics
    (which have no "embedded raster image" for pdfplumber to extract).
    """
    pdf_path = str(pdf_path)
    pages: list[ParsedPage] = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            try:
                tables = [t for t in (page.extract_tables() or []) if t]
            except Exception:
                tables = []
            images = _extract_embedded_images(pdf_path, i, page)
            if render_full_pages:
                images.append(_render_full_page(pdf_path, i))
            pages.append(ParsedPage(page_number=i, text=text, tables=tables, images=images))

    return ParsedDocument(source_path=pdf_path, pages=pages)
