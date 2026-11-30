"""Card detection with MobileSAM (Segment Anything).

Why: on a real face-cam frame (card held up in front of a hoodie, face, posters
and monitors) the card's outline touches everything around it, so classic
edge/contour detection finds nothing usable. SAM segments "the object under
this point" regardless of clutter. On the first real recording it cut out the
whole card in 19/19 frames (aspect 0.71-0.72, true 0.716). ~35 ms/frame on an
RTX 3080 (fp16 encoder replayed as a CUDA graph, masks screened on the GPU).

Where to point SAM:
- target box (optional): a few points inside an on-screen box, only that area counts;
- tracking: once a card is found, points on where it was in the previous frame;
- search: with no box and no card yet, a grid of points over the whole frame.
  Several card-shaped objects can come back (a poster, a picture frame); the
  session checks them with the card identifier, which only recognises real cards.

A point can be ambiguous (the art box or the whole card), so SAM returns three
masks per point and we keep the largest card-shaped one. The image is encoded
once per frame; extra points only add work to SAM's small decoder.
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
# Prompt points, as offsets from the target box (or tracked card) centre in box widths/heights.
PROMPT_OFFSETS = [(0, 0), (0, -0.2), (0, 0.2), (-0.2, 0), (0.2, 0)]
GRID = (8, 5)          # prompt grid over the whole frame when there's no box and no card yet
TRACK_MARGIN = 0.5     # a tracked card may move this much (of its size) between frames
MIN_AREA_FRAC = 0.01   # mask size as a fraction of the frame, screened at low resolution
MAX_AREA_FRAC = 0.6
MIN_BBOX_FILL = 0.5    # mask area / its bounding box (a card tilted 25 degrees still fills ~0.55)
MAX_CANDIDATES = 4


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
        self._graphs: dict = {}  # prompt shape -> (CUDAGraph, static inputs, static output); "broken" if capture fails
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
        """Image encoder + mask decoder. On CUDA these are recorded once per prompt
        count as a CUDA graph and replayed: launching SAM's hundreds of small
        kernels from Python costs more than running them (~38 ms eager vs ~15 ms
        of GPU work)."""
        import torch

        sparse, dense = self._prompts(pts)
        if x.device.type != "cuda" or self._graphs.get("broken"):
            return self._forward(x, sparse, dense)
        key = (tuple(sparse.shape), tuple(dense.shape))
        if key not in self._graphs:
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
                self._graphs[key] = (g, static, out)
            except Exception:  # some setups can't capture graphs: stay eager
                self._graphs["broken"] = True
                torch.cuda.synchronize()
                return self._forward(x, sparse, dense)
        g, static, out = self._graphs[key]
        for dst, src in zip(static, (x, sparse, dense)):
            dst.copy_(src)
        g.replay()
        return out.clone()

    def _masks(self, frame_bgr: np.ndarray, points, search, max_masks: int = 8):
        """SAM masks for each point prompt (3 per point), straight from the model
        rather than through Ultralytics' predictor, which spends most of its time
        on bookkeeping. The frame is resized on the GPU and the encoder runs in
        fp16. Masks are screened on SAM's own 256x256 output (inside the search
        area, plausible size and solidity, not a duplicate); only the few
        survivors are upscaled and sent to the CPU.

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
            low = self._run_model(x, pts).flatten(0, 1).float()  # (prompts * 3, 256, 256)

            # screen at low resolution: one low-res pixel is k input pixels
            k = size // low.shape[-1]
            lh, lw = -(-nh // k), -(-nw // k)
            m = low[:, :lh, :lw] > model.mask_threshold
            sx0, sy0, sx1, sy1 = search
            lx0, ly0 = max(0, int(sx0 * s / k)), max(0, int(sy0 * s / k))
            lx1, ly1 = min(lw, -(-int(sx1 * s) // k)), min(lh, -(-int(sy1 * s) // k))
            area = m.flatten(1).sum(1).float()
            inside = m[:, ly0:ly1, lx0:lx1].flatten(1).sum(1).float()
            rows, cols = m.any(2), m.any(1)
            idx_r = torch.arange(lh, device=dev).expand_as(rows)
            idx_c = torch.arange(lw, device=dev).expand_as(cols)
            r0 = torch.where(rows, idx_r, lh).min(1).values
            r1 = torch.where(rows, idx_r, -1).max(1).values
            c0 = torch.where(cols, idx_c, lw).min(1).values
            c1 = torch.where(cols, idx_c, -1).max(1).values
            bbox_area = ((r1 - r0 + 1) * (c1 - c0 + 1)).clamp(min=1).float()
            frac = area / (lh * lw)
            ok = (inside >= 0.98 * area) & (frac >= MIN_AREA_FRAC) & (frac <= MAX_AREA_FRAC) & (area / bbox_area >= MIN_BBOX_FILL)
            flat = m.flatten(1).float()
            inter = flat @ flat.T
            iou = inter / (area[:, None] + area[None, :] - inter).clamp(min=1)
            ok_c, area_c, iou_c = ok.cpu().numpy(), area.cpu().numpy(), iou.cpu().numpy()
            keep = []
            for i in np.argsort(-area_c):
                if ok_c[i] and all(iou_c[i, j] < 0.9 for j in keep):
                    keep.append(int(i))
                    if len(keep) >= max_masks:
                        break
            if not keep:
                return [], s
            # upscale only the survivors, each cropped to its bounding box
            boxes = torch.stack([r0, r1, c0, c1], 1)[keep].cpu().numpy()
            out = []
            for i, (a0, a1, b0, b1) in zip(keep, boxes):
                a0, b0 = max(0, int(a0) - 2), max(0, int(b0) - 2)
                a1, b1 = min(lh - 1, int(a1) + 2), min(lw - 1, int(b1) + 2)
                crop = low[i, a0:a1 + 1, b0:b1 + 1][None, None]
                up = F.interpolate(crop, scale_factor=k, mode="bilinear", align_corners=False)[0, 0] > model.mask_threshold
                out.append((up.to(torch.uint8).mul_(255).cpu().numpy(), b0 * k, a0 * k))
        return out, s

    def detect(self, frame_bgr: np.ndarray, target: Target | None = None, *, track: np.ndarray | None = None,
               return_debug: bool = False):
        """Find the card (see the module docstring for the three modes). The best
        candidate is returned; others, if any, are in `.alternatives`."""
        h, w = frame_bgr.shape[:2]
        if target is not None:
            x0, y0, x1, y1 = target.box(w, h)
            bw, bh = x1 - x0, y1 - y0
            points = [[target.cx * w + dx * bw, target.cy * h + dy * bh] for dx, dy in PROMPT_OFFSETS]
            search = target.search_rect(w, h)
            mode = "target"
        elif track is not None:
            (x0, y0), (x1, y1) = track.min(0), track.max(0)
            bw, bh = x1 - x0, y1 - y0
            cx, cy = track.mean(0)
            points = [[cx + dx * bw, cy + dy * bh] for dx, dy in PROMPT_OFFSETS]
            search = (max(0.0, x0 - TRACK_MARGIN * bw), max(0.0, y0 - TRACK_MARGIN * bh),
                      min(float(w), x1 + TRACK_MARGIN * bw), min(float(h), y1 + TRACK_MARGIN * bh))
            mode = "track"
        else:
            gx, gy = GRID
            points = [[w * (0.06 + 0.88 * (i + 0.5) / gx), h * (0.08 + 0.84 * (j + 0.5) / gy)] for j in range(gy) for i in range(gx)]
            search = (0.0, 0.0, float(w), float(h))
            mode = "search"
        sx0, sy0, sx1, sy1 = search = tuple(float(v) for v in search)

        with self._lock:  # one model, one image at a time
            masks, s = self._masks(frame_bgr, points, search)

        found = []
        for m, ox, oy in masks:
            res = mask_to_quad(m)
            if res is None:
                continue
            q, area, fill, err = res
            q, area = (q + [ox, oy]) / s, area / (s * s)
            if err > MAX_ASPECT_ERR or fill < MIN_FILL or not is_upright(q):
                continue
            # must sit inside the search area: keeps a background poster from winning
            if q[:, 0].min() < sx0 - 2 or q[:, 1].min() < sy0 - 2 or q[:, 0].max() > sx1 + 2 or q[:, 1].max() > sy1 + 2:
                continue
            found.append((q, area, fill, err, (m, ox, oy)))
        found.sort(key=lambda f: -f[1])
        found = found[:MAX_CANDIDATES]

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if found else None
        dets = []
        for q, area, fill, err, _ in found:
            refined = refine_quad(gray, q)
            score = (area / (w * h)) * (1 - err / MAX_ASPECT_ERR * 0.5) * fill
            d = Detection(
                order_corners(refined) if refined is not None else q, score, area / (w * h),
                quad_aspect(q), fill, "sam", refined is not None, 1.0,
            )
            d.mode = mode
            dets.append(d)
        det = dets[0] if dets else None
        if det is not None:
            det.alternatives = dets[1:]
        if not return_debug:
            return det
        small_w = 640
        vis = np.zeros((round(h * small_w / w), small_w), np.uint8)
        for i, f in enumerate(found):
            m, ox, oy = f[4]
            full = np.zeros((round(h * s), round(w * s)), np.uint8)
            full[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m if i == 0 else m // 3
            vis = np.maximum(vis, cv2.resize(full, (small_w, vis.shape[0]), interpolation=cv2.INTER_NEAREST))
        return det, {"candidates": len(masks), "search_rect": [sx0, sy0, sx1, sy1], "points": points, "edges": vis, "mode": mode}


_shared: SamCardDetector | None = None


def shared() -> SamCardDetector:
    """One loaded model for the whole server."""
    global _shared
    if _shared is None:
        _shared = SamCardDetector()
    return _shared
