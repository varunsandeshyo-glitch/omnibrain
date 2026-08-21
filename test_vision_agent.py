import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from app.vision.vision_agent import VisionAgent


def _make_labeled_bar_chart() -> Image.Image:
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    ax.bar(["Q1", "Q2"], [100, 200])
    ax.text(0, 105, "$100", ha="center")
    ax.text(1, 205, "$200", ha="center")
    fig.canvas.draw()
    rgba = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), rgba, "raw", "RGBA", 0, 1).convert("RGB")
    plt.close(fig)
    return img


class TestVisionAgent(unittest.TestCase):
    def test_ocr_extracts_numbers_from_labeled_chart(self):
        agent = VisionAgent()
        img = _make_labeled_bar_chart()
        reading = agent.analyze(img)
        self.assertTrue(reading.extracted_numbers, "expected at least one OCR'd number/label")
        joined = " ".join(reading.extracted_numbers)
        self.assertTrue("100" in joined or "200" in joined)

    def test_summarize_handles_blank_image_gracefully(self):
        agent = VisionAgent()
        blank = Image.new("RGB", (200, 200), color="white")
        reading = agent.analyze(blank)
        summary = agent.summarize(reading)
        self.assertIsInstance(summary, str)
        self.assertTrue(summary)  # never raises, never empty


if __name__ == "__main__":
    unittest.main()
