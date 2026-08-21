"""
ImageEmbedder
=============
Production target (see requirements.txt): CLIP (via
`sentence-transformers`'s `clip-ViT-B-32`) for joint text/image embeddings.

This build's implementation: a fixed-length, deterministic hand-crafted
feature vector combining an HSV color histogram (captures palette / chart
color-coding) with a HOG descriptor (captures shape/edge structure such as
bar outlines and axis lines) computed via OpenCV + scikit-image. No network
or downloaded weights required.

Swap point: replace `ImageEmbedder.embed()` with a CLIP forward pass; the
returned vector is still L2-normalized and consumed the same way by the
vector store, so no other file needs to change.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog

RESIZE_DIM = (128, 128)
HIST_BINS = (8, 8, 8)


class ImageEmbedder:
    def __init__(self):
        # HSV histogram (8*8*8=512) + HOG on a 128x128 grayscale image
        # (9 orientations, 16x16 cells, 2x2 block -> 7*7*4*9 = 1764)
        self.dim = HIST_BINS[0] * HIST_BINS[1] * HIST_BINS[2] + 1764

    def _load(self, image: "str | Path | Image.Image | np.ndarray") -> np.ndarray:
        if isinstance(image, np.ndarray):
            bgr = image
        elif isinstance(image, Image.Image):
            bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        else:
            bgr = cv2.imread(str(image))
            if bgr is None:
                # Fallback via PIL for formats cv2 struggles with
                pil = Image.open(image).convert("RGB")
                bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        return cv2.resize(bgr, RESIZE_DIM, interpolation=cv2.INTER_AREA)

    def embed(self, image: "str | Path | Image.Image | np.ndarray") -> np.ndarray:
        bgr = self._load(image)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hog_feats = hog(
            gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            feature_vector=True,
        )

        vec = np.concatenate([hist.astype(np.float32), hog_feats.astype(np.float32)])
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.astype(np.float32)
