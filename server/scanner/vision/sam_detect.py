"""Card detection with MobileSAM (Segment Anything), prompted inside the target box.

Why: on a real face-cam frame (card held up in front of a hoodie, face, posters
and monitors) the card's outline touches everything around it, so classic
edge/contour detection finds nothing usable. SAM segments "the object under
this point" regardless of clutter. On the first real recording it cut out the
whole card in 19/19 frames (aspect 0.71-0.72, true 0.716), ~45 ms/frame on an
RTX 3080.

A point can be ambiguous (the art box or the whole card), so SAM returns three
masks per point and we keep the largest one that is card-shaped. Several points
spread over the target box make an off-centre card still get hit; the image is
encoded once per frame and each extra point only runs SAM's small decoder.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .. import config
from .detect import CARD_ASPECT, Detection, Target, _side, fit_quad, is_upright, order_corners, quad_aspect, refine_quad

MODEL_NAME = "mobile_sam.pt"
SAM_INPUT_WIDTH = 960
MAX_ASPECT_ERR = np.log(1.15)
MIN_FILL = 0.9
# Prompt points, as offsets from the target box centre in box widths/heights.
PROMPT_OFFSETS = [(0, 0), (0, -0.2), (0, 0.2), (-0.2, 0), (0.2, 0)]


def model_path() -> Path:
    return config.MODELS_DIR / MODEL_NAME


def available() -> bool:
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return True


def mask_to_quad(mask: np.ndarray):
    """(quad, area, fill, aspect_err) for the largest blob of a binary mask, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 100:
        return None
    box = order_corners(cv2.boxPoints(cv2.minAreaRect(c)))
    q = fit_quad(c.reshape(-1, 2).astype(np.float32), box, 0.15 * min(_side(box, 0), _side(box, 1)))
    q = order_corners(q) if q is not None else box
    area = cv2.contourArea(q)
    if area <= 0:
        return None
    aspect = quad_aspect(q)
    return q, area, min(1.0, cv2.contourArea(c) / area), abs(np.log(aspect / CARD_ASPECT)) if aspect > 0 else 9.0


class SamCardDetector:
    """Lazily loads MobileSAM on first use (downloads ~40 MB to MODELS_DIR once)."""

    def __init__(self, device: str | None = None) -> None:
        self._pred = None
        self._lock = threading.Lock()
        self.device = device

    def _predictor(self):
        if self._pred is None:
            import os

            from ultralytics.models.sam import Predictor

            path = model_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            cwd = os.getcwd()
            os.chdir(path.parent)  # Ultralytics downloads missing weights into the cwd
            try:
                overrides = dict(task="segment", mode="predict", imgsz=1024, model=MODEL_NAME, verbose=False, save=False)
                if self.device:
                    overrides["device"] = self.device
                self._pred = Predictor(overrides=overrides)
                self._pred.setup_model(model=None, verbose=False)
            finally:
                os.chdir(cwd)
        return self._pred

    def detect(self, frame_bgr: np.ndarray, target: Target, *, return_debug: bool = False):
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = target.box(w, h)
        bw, bh = x1 - x0, y1 - y0
        points = [[target.cx * w + dx * bw, target.cy * h + dy * bh] for dx, dy in PROMPT_OFFSETS]
        sx0, sy0, sx1, sy1 = target.search_rect(w, h)

        # SAM resizes to 1024 internally, so a ~960px copy loses little and makes
        # encoding and mask handling ~2x faster. Corners are refined at full res.
        s = min(1.0, SAM_INPUT_WIDTH / w)
        small = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame_bgr
        with self._lock:  # one predictor holds one image's features at a time
            pred = self._predictor()
            pred.set_image(small)
            # all points in one batched call: each is its own prompt, 3 masks each
            r = pred(points=[[[x * s, y * s]] for x, y in points], labels=[[1]] * len(points), multimask_output=True)[0]
            masks = list(r.masks.data.cpu().numpy().astype(np.uint8) * 255) if r.masks is not None else []
            pred.reset_image()

        best, best_mask = None, None
        for m in masks:
            res = mask_to_quad(m)
            if res is None:
                continue
            q, area, fill, err = res
            q, area = q / s, area / (s * s)
            if err > MAX_ASPECT_ERR or fill < MIN_FILL or not is_upright(q):
                continue
            # must sit inside the search area: keeps a background poster from winning
            if q[:, 0].min() < sx0 or q[:, 1].min() < sy0 or q[:, 0].max() > sx1 or q[:, 1].max() > sy1:
                continue
            if best is None or area > best[1]:
                best, best_mask = (q, area, fill, err), m

        det = None
        if best is not None:
            q, area, fill, err = best
            refined = refine_quad(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), q)
            score = (area / (w * h)) * (1 - err / MAX_ASPECT_ERR * 0.5) * fill
            det = Detection(
                order_corners(refined) if refined is not None else q, score, area / (w * h),
                quad_aspect(q), fill, "sam", refined is not None, 1.0,
            )
        if not return_debug:
            return det
        small_w = 640
        vis = np.zeros((round(h * small_w / w), small_w), np.uint8)
        if best_mask is not None:
            vis = cv2.resize(best_mask, (small_w, vis.shape[0]), interpolation=cv2.INTER_NEAREST)
        return det, {"candidates": len(masks), "search_rect": [sx0, sy0, sx1, sy1], "points": points, "edges": vis}


_shared: SamCardDetector | None = None


def shared() -> SamCardDetector:
    """One loaded model for the whole server."""
    global _shared
    if _shared is None:
        _shared = SamCardDetector()
    return _shared
