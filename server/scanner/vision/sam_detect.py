"""Card detection with MobileSAM (Segment Anything), prompted inside the target box.

Why: on a real face-cam frame (card held up in front of a hoodie, face, posters
and monitors) the card's outline touches everything around it, so classic
edge/contour detection finds nothing usable. SAM segments "the object under
this point" regardless of clutter. On the first real recording it cut out the
whole card in 19/19 frames (aspect 0.71-0.72, true 0.716). ~40 ms/frame on an
RTX 3080 (fp16 encoder replayed as a CUDA graph, masks handled on the GPU).

A point can be ambiguous (the art box or the whole card), so SAM returns three
masks per point and we keep the largest one that is card-shaped. Several points
spread over the target box make an off-centre card still get hit; the image is
encoded once per frame and each extra point only adds work to SAM's small decoder.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .. import config
from .detect import CARD_ASPECT, Detection, Target, _side, fit_quad, is_upright, order_corners, quad_aspect, refine_quad

MODEL_NAME = "mobile_sam.pt"
SAM_SIZE = 1024  # SAM's own input size (longest side), fixed by the model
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
        self._graph = None  # (prompt shape, CUDAGraph, static input, static points, static output)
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

    def _prompts(self, pts):
        """Prompt embeddings (cheap, but uses boolean indexing, so not graph-capturable)."""
        import torch

        labels = torch.ones(pts.shape[0], 1, dtype=torch.int32, device=pts.device)
        return self._pred.model.prompt_encoder(points=(pts, labels), boxes=None, masks=None)

    def _forward(self, x, sparse, dense):
        import torch

        model = self._pred.model
        # autocast weight caching must be off for CUDA graph capture
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.device.type == "cuda", cache_enabled=False):
            feats = model.image_encoder(x)
            low, _ = model.mask_decoder(
                image_embeddings=feats, image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=True,
            )
        return low

    def _run_model(self, x, pts):
        """Image encoder + mask decoder. On CUDA these are recorded once as a CUDA
        graph and replayed: launching SAM's hundreds of small kernels from Python
        costs more than running them (~38 ms eager vs ~15 ms of GPU work)."""
        import torch

        sparse, dense = self._prompts(pts)
        if x.device.type != "cuda" or self._graph is False:
            return self._forward(x, sparse, dense)
        key = (tuple(sparse.shape), tuple(dense.shape))
        if self._graph is None or self._graph[0] != key:
            try:
                static = (x.clone(), sparse.clone(), dense.clone())
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._forward(*static)
                torch.cuda.current_stream().wait_stream(stream)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = self._forward(*static)
                self._graph = (key, g, static, out)
            except Exception:  # some setups can't capture graphs: stay eager
                self._graph = False
                torch.cuda.synchronize()
                return self._forward(x, sparse, dense)
        _, g, static, out = self._graph
        for dst, src in zip(static, (x, sparse, dense)):
            dst.copy_(src)
        g.replay()
        return out.clone()

    def _masks(self, frame_bgr: np.ndarray, points, search):
        """SAM masks for each point prompt (3 per point), straight from the model
        rather than through Ultralytics' predictor, which spends most of its time
        on bookkeeping: the frame is resized on the GPU, the encoder runs in fp16,
        masks are thresholded and de-duplicated on the GPU, and only the search
        area of each distinct mask comes back to the CPU.

        Returns ([(mask uint8, x offset, y offset)], scale) where mask coordinates
        are frame coordinates times `scale`, minus the offset."""
        import torch
        import torch.nn.functional as F

        pred = self._predictor()
        model, dev = pred.model, pred.device
        h, w = frame_bgr.shape[:2]
        size = SAM_SIZE
        s = size / max(h, w)
        nh, nw = round(h * s), round(w * s)
        with torch.inference_mode():
            x = torch.from_numpy(frame_bgr).to(dev, non_blocking=True).permute(2, 0, 1)[None].float()
            x = F.interpolate(x[:, [2, 1, 0]], size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
            x = (x - pred.mean) / pred.std
            x = F.pad(x, (0, size - nw, 0, size - nh))  # SAM's letterbox: pad right and bottom
            pts = torch.tensor([[[px * s, py * s]] for px, py in points], device=dev, dtype=torch.float32)
            low = self._run_model(x, pts)
            # only the search area matters
            sx0, sy0, sx1, sy1 = (max(0, round(v * s)) for v in search)
            sx1, sy1 = min(sx1, nw), min(sy1, nh)
            logits = F.interpolate(low.flatten(0, 1)[:, None].float(), size=(size, size), mode="bilinear", align_corners=False)
            whole = logits[:, 0, :nh, :nw] > model.mask_threshold
            m = whole[:, sy0:sy1, sx0:sx1]
            # drop masks that spill outside the search area (background, posters),
            # then empty and duplicate ones (neighbouring points often agree)
            flat = m.flatten(1).float()
            area = flat.sum(1)
            area = torch.where(area >= 0.99 * whole.flatten(1).sum(1), area, torch.zeros_like(area))
            inter = flat @ flat.T
            iou = inter / (area[:, None] + area[None, :] - inter).clamp(min=1)
            keep = []
            area_c, iou_c = area.cpu().numpy(), iou.cpu().numpy()
            for i in np.argsort(-area_c):
                if area_c[i] >= 100 and all(iou_c[i, j] < 0.95 for j in keep):
                    keep.append(int(i))
            out = m[keep].to(torch.uint8).mul_(255).cpu().numpy() if keep else []
        return [(mk, sx0, sy0) for mk in out], s

    def detect(self, frame_bgr: np.ndarray, target: Target, *, return_debug: bool = False):
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = target.box(w, h)
        bw, bh = x1 - x0, y1 - y0
        points = [[target.cx * w + dx * bw, target.cy * h + dy * bh] for dx, dy in PROMPT_OFFSETS]
        sx0, sy0, sx1, sy1 = target.search_rect(w, h)

        with self._lock:  # one model, one image at a time
            masks, s = self._masks(frame_bgr, points, (sx0, sy0, sx1, sy1))

        best, best_mask = None, None
        for m, ox, oy in masks:
            res = mask_to_quad(m)
            if res is None:
                continue
            q, area, fill, err = res
            q, area = (q + [ox, oy]) / s, area / (s * s)
            if err > MAX_ASPECT_ERR or fill < MIN_FILL or not is_upright(q):
                continue
            # must sit inside the search area: keeps a background poster from winning
            if q[:, 0].min() < sx0 or q[:, 1].min() < sy0 or q[:, 0].max() > sx1 or q[:, 1].max() > sy1:
                continue
            if best is None or area > best[1]:
                best, best_mask = (q, area, fill, err), (m, ox, oy)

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
            m, ox, oy = best_mask
            full = np.zeros((round(h * s), round(w * s)), np.uint8)
            full[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
            vis = cv2.resize(full, (small_w, vis.shape[0]), interpolation=cv2.INTER_NEAREST)
        return det, {"candidates": len(masks), "search_rect": [sx0, sy0, sx1, sy1], "points": points, "edges": vis}


_shared: SamCardDetector | None = None


def shared() -> SamCardDetector:
    """One loaded model for the whole server."""
    global _shared
    if _shared is None:
        _shared = SamCardDetector()
    return _shared
