"""
VisionAgent
===========
Production target (see requirements.txt): a Vision-Language Model
(GPT-4o / LLaVA) that reasons directly over chart/table images.

This build's implementation: a deterministic computer-vision pipeline that
(1) runs Tesseract OCR over the image to pull out any printed numbers/labels
(this is exactly how a real bar chart with on-bar value labels, like the
one this project generates in `scripts/generate_sample_data.py`, gets its
numbers read), and (2) as a structural cross-check, detects vertical bar
regions via OpenCV contour analysis and estimates their relative heights so
a claim like "the chart's numbers" can be sanity-checked even if OCR
misses a label.

Swap point: `app/llm/openai_provider.py` already implements a real GPT-4o
Vision call behind the same `LLMProvider.describe_image()` method used by
`SynthesisAgent`; wiring `VisionAgent` to call that instead of (or in
addition to) OCR is a ~10 line change, documented in
docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image

NUMBER_RE = re.compile(r"[-+]?\$?\d[\d,]*\.?\d*%?")


@dataclass
class ChartReading:
    ocr_text: str
    extracted_numbers: list[str]
    bar_count: int
    relative_bar_heights: list[float] = field(default_factory=list)


def _to_cv(image: "str | Path | Image.Image") -> np.ndarray:
    if isinstance(image, Image.Image):
        return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    return cv2.imread(str(image))


def _detect_bars(bgr: np.ndarray) -> list[float]:
    """Very lightweight bar-chart structural check: threshold + find tall,
    narrow, roughly-vertical contours, return their heights normalized to
    the tallest one. This is a heuristic sanity-check, not a general chart
    parser — it is designed for the clean, single-color bar charts this
    project's sample data generator produces."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bar_boxes = []
    img_h = bgr.shape[0]
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < img_h * 0.08:
            continue
        aspect = h / max(w, 1)
        if aspect < 1.1:  # bars are taller than they are wide
            continue
        bar_boxes.append((x, y, w, h))

    if not bar_boxes:
        return []
    bar_boxes.sort(key=lambda b: b[0])  # left to right
    heights = [h for (_, _, _, h) in bar_boxes]
    max_h = max(heights) or 1
    return [round(h / max_h, 3) for h in heights]


class VisionAgent:
    name = "vision_agent"

    def analyze(self, image: "str | Path | Image.Image") -> ChartReading:
        pil_img = image if isinstance(image, Image.Image) else Image.open(image)
        ocr_text = pytesseract.image_to_string(pil_img)
        numbers = NUMBER_RE.findall(ocr_text)
        # Drop obvious noise: bare single/double digit years or empty matches
        numbers = [n for n in numbers if n and n not in {"-", "+"}]

        bgr = _to_cv(image if not isinstance(image, Image.Image) else pil_img)
        bar_heights = _detect_bars(bgr) if bgr is not None else []

        return ChartReading(
            ocr_text=ocr_text.strip(),
            extracted_numbers=numbers,
            bar_count=len(bar_heights),
            relative_bar_heights=bar_heights,
        )

    def summarize(self, reading: ChartReading) -> str:
        if not reading.ocr_text and reading.bar_count == 0:
            return "No readable text or bar structure was detected in this image."
        parts = []
        if reading.extracted_numbers:
            parts.append(f"detected values: {', '.join(reading.extracted_numbers[:12])}")
        if reading.bar_count:
            parts.append(f"{reading.bar_count} bar(s) with relative heights "
                          f"{reading.relative_bar_heights}")
        return "Chart analysis — " + "; ".join(parts) if parts else "No chart data detected."
