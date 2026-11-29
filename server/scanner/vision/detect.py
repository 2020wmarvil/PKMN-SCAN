"""Find a Pokémon card in a webcam frame and warp it flat.

Pipeline:
1. Downscale to PROC_WIDTH and build binary maps (Canny edges with gap
   closing, Otsu threshold and its inverse), because no single map works on
   every background.
2. Every large contour gets a starting quad from its minimum-area rectangle.
   Each side is then re-fitted to the contour points near it (see `_fit_side`),
   which ignores bumps like a thumb holding the card.
3. Candidates are scored on size, card proportions (63x88 mm) and how well the
   contour fills the quad. Best one wins.
4. The winner is refined on the full-resolution frame: each side is fitted to
   the Canny edge pixels near it, preferring the outermost strong edge so the
   card's inner border line isn't mistaken for its outline. Sides are
   intersected, which gives sharp virtual corners despite the rounded corners.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CARD_W, CARD_H = 630, 880
CARD_ASPECT = CARD_W / CARD_H  # 0.716
PROC_WIDTH = 640

MIN_AREA_FRAC = 0.03           # card must cover at least 3% of the frame
MAX_AREA_FRAC = 0.92           # ...and not basically the whole frame
MAX_ASPECT_ERR = np.log(1.35)  # perspective may stretch proportions by 35%
MIN_FILL = 0.85                # contour area / quad area
CORNER_TRIM = 0.12             # ignore this fraction at each end of a side (rounded corners)
MIN_SPAN = 0.4                 # a side's edge points must cover 40% of its length
RANSAC_ITERS = 150
RANSAC_MAX_PTS = 1500
_RNG = np.random.default_rng(0)  # fixed seed: same frame, same answer

# Fixed Canny thresholds (on a 5x5-blurred image). Brightness-relative ones
# fail on light desks, where the faint silver-border edge vanishes.
CANNY_LO, CANNY_HI = 20, 50


@dataclass
class Detection:
    corners: np.ndarray  # (4, 2) float32, tl tr br bl, full-frame pixels, portrait
    score: float
    area_frac: float
    aspect: float
    fill: float
    method: str
    refined: bool

    def corners_list(self) -> list[list[float]]:
        return [[round(float(x), 1), round(float(y), 1)] for x, y in self.corners]


# ---------------------------------------------------------------- geometry

def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise starting top-left, then rotate so the quad is
    portrait (the first edge, tl->tr, is a short side)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise on screen (y points down)
    pts = np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)
    if _side(pts, 0) + _side(pts, 2) > _side(pts, 1) + _side(pts, 3):
        pts = np.roll(pts, -1, axis=0)  # landscape: make a short side the top
    return pts


def _side(q: np.ndarray, i: int) -> float:
    return float(np.linalg.norm(q[(i + 1) % 4] - q[i]))


def quad_aspect(q: np.ndarray) -> float:
    """Width / height using average opposite side lengths (q ordered tl tr br bl)."""
    w = (_side(q, 0) + _side(q, 2)) / 2
    h = (_side(q, 1) + _side(q, 3)) / 2
    return w / h if h else 0.0


def _line_intersection(l1, l2) -> np.ndarray | None:
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    a = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    t, _ = np.linalg.solve(a, np.array([x2 - x1, y2 - y1], dtype=np.float64))
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def _fit_side(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray, band: float, min_pts: int):
    """Fit a line to the points near side p0->p1 of a clockwise quad.

    RANSAC: candidate lines through random point pairs are scored by inlier
    count. Lines whose inliers cover less than MIN_SPAN of the side are dropped
    (a thumb's arc), and among the well-supported rest (at least 60% of the best
    count) the outermost wins, so the card's outline beats its inner border
    line. The winner is re-fitted to its inliers."""
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length < 1:
        return None
    u = d / length
    n = np.array([u[1], -u[0]], dtype=np.float32)  # outward normal for clockwise order
    rel = pts - p0
    t = rel @ u / length
    s = rel @ n
    m = (t > CORNER_TRIM) & (t < 1 - CORNER_TRIM) & (np.abs(s) < band)
    if m.sum() < min_pts:
        return None
    sel, off, pos = pts[m], s[m], t[m]
    if len(sel) > RANSAC_MAX_PTS:  # plenty for a line; keeps the matrix small
        idx = _RNG.choice(len(sel), RANSAC_MAX_PTS, replace=False)
        sel, off, pos = sel[idx], off[idx], pos[idx]
        min_pts = min(min_pts, RANSAC_MAX_PTS // 4)
    tol = max(1.0, band / 12)

    i1 = _RNG.integers(0, len(sel), RANSAC_ITERS)
    i2 = _RNG.integers(0, len(sel), RANSAC_ITERS)
    ok = np.abs(pos[i1] - pos[i2]) > 0.2  # pairs well apart along the side
    a, b = sel[i1], sel[i2]
    d = b - a
    norm = np.linalg.norm(d, axis=1)
    ok &= norm > 0
    nrm = np.stack([d[:, 1], -d[:, 0]], axis=1) / np.maximum(norm, 1e-6)[:, None]
    dist = np.abs(sel @ nrm.T - (a * nrm).sum(axis=1))  # (points, iters)
    inl = (dist < tol) & ok
    counts = inl.sum(axis=0)
    span = np.where(inl, pos[:, None], np.inf).min(axis=0)
    span = np.where(inl, pos[:, None], -np.inf).max(axis=0) - span
    eligible = (counts >= min_pts) & (span >= MIN_SPAN)
    if not eligible.any():
        return None
    mean_off = (inl * off[:, None]).sum(axis=0) / np.maximum(counts, 1)
    strong = eligible & (counts >= 0.6 * counts[eligible].max())
    k = int(np.argmax(np.where(strong, mean_off, -np.inf)))
    return cv2.fitLine(sel[inl[:, k]], cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(4)


def fit_quad(pts: np.ndarray, init: np.ndarray, band: float, min_frac: float = 0.15) -> np.ndarray | None:
    """Re-fit all four sides of `init` (tl tr br bl) to `pts` and intersect them."""
    lines = []
    for i in range(4):
        min_pts = max(10, int(min_frac * _side(init, i)))
        line = _fit_side(pts, init[i], init[(i + 1) % 4], band, min_pts)
        if line is None:
            return None
        lines.append(line)
    corners = [_line_intersection(lines[i - 1], lines[i]) for i in range(4)]  # corner i = side i-1 x side i
    if any(c is None for c in corners):
        return None
    return np.array(corners, dtype=np.float32)


# ---------------------------------------------------------------- coarse stage

def _canny(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), CANNY_LO, CANNY_HI)


def _binary_maps(gray: np.ndarray) -> list[tuple[str, np.ndarray]]:
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(_canny(gray), cv2.MORPH_CLOSE, k5, iterations=2)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return [("canny", closed), ("otsu", otsu), ("otsu-inv", cv2.bitwise_not(otsu))]


def find_candidates(gray_small: np.ndarray) -> list[Detection]:
    """All plausible card quads in a downscaled grayscale frame (proc coords)."""
    h, w = gray_small.shape
    frame_area = float(h * w)
    out: list[Detection] = []
    for name, binary in _binary_maps(gray_small):
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA_FRAC * frame_area:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            if hull_area > MAX_AREA_FRAC * frame_area:
                continue
            box = order_corners(cv2.boxPoints(cv2.minAreaRect(cnt)))
            pts = cnt.reshape(-1, 2).astype(np.float32)
            band = 0.15 * min(_side(box, 0), _side(box, 1))
            q = fit_quad(pts, box, band)
            kind = "lines"
            if q is None:
                q, kind = box, "rect"
            q = order_corners(q)
            q_area = cv2.contourArea(q)
            if q_area <= 0:
                continue
            fill = min(1.0, area / q_area)
            if fill < MIN_FILL:
                continue
            aspect = quad_aspect(q)
            err = abs(np.log(aspect / CARD_ASPECT)) if aspect > 0 else 9.0
            if err > MAX_ASPECT_ERR:
                continue
            area_frac = q_area / frame_area
            if area_frac > MAX_AREA_FRAC:
                continue
            score = area_frac * (1 - err / MAX_ASPECT_ERR * 0.5) * fill
            out.append(Detection(q, score, area_frac, aspect, fill, f"{name}/{kind}", False))
    out.sort(key=lambda d: d.score, reverse=True)
    return out


# ---------------------------------------------------------------- fine stage

def refine_quad(gray: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Re-fit the sides of `quad` (full-res coords) to full-res edge pixels.
    None if the refinement isn't trustworthy."""
    diag = float(np.linalg.norm(quad[2] - quad[0]))
    band = max(5.0, 0.025 * diag)
    x0, y0 = np.floor(quad.min(axis=0) - band * 2).astype(int)
    x1, y1 = np.ceil(quad.max(axis=0) + band * 2).astype(int)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(gray.shape[1], x1), min(gray.shape[0], y1)
    ys, xs = np.nonzero(_canny(gray[y0:y1, x0:x1]))
    if len(xs) < 50:
        return None
    pts = np.stack([xs + x0, ys + y0], axis=1).astype(np.float32)
    refined = fit_quad(pts, quad, band, min_frac=0.2)
    if refined is None or np.max(np.linalg.norm(refined - quad, axis=1)) > band * 2:
        return None  # moved too far: probably locked onto something else
    return refined


def detect_card(frame_bgr: np.ndarray, *, return_debug: bool = False):
    """Best card detection in a BGR frame, or None.

    Returns `detection`, or `(detection, debug)` when return_debug is set, where
    debug has the downscaled edge map and the candidate count."""
    h, w = frame_bgr.shape[:2]
    scale = PROC_WIDTH / w if w > PROC_WIDTH else 1.0
    small = cv2.resize(frame_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale != 1 else frame_bgr
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    cands = find_candidates(gray_small)

    det = None
    if cands:
        best = cands[0]
        quad = best.corners / scale
        refined = refine_quad(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), quad)
        det = Detection(
            order_corners(refined) if refined is not None else quad,
            best.score, best.area_frac, best.aspect, best.fill, best.method, refined is not None,
        )
    if not return_debug:
        return det
    return det, {"candidates": len(cands), "edges": _binary_maps(gray_small)[0][1]}


def warp_card(frame_bgr: np.ndarray, corners: np.ndarray, size: tuple[int, int] = (CARD_W, CARD_H)) -> np.ndarray:
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(frame_bgr, m, (w, h), flags=cv2.INTER_LINEAR)


def sharpness(img_bgr: np.ndarray) -> float:
    """Variance of the Laplacian: higher is sharper. Webcam blur drops it a lot."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
