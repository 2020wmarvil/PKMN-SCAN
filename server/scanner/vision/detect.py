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

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

CARD_W, CARD_H = 630, 880
CARD_ASPECT = CARD_W / CARD_H  # 0.716
PROC_WIDTH = 640

MIN_AREA_FRAC = 0.03           # card must cover at least 3% of the frame
MAX_AREA_FRAC = 0.92           # ...and not basically the whole frame
MAX_ASPECT_ERR = np.log(1.20)  # perspective may stretch proportions by 20% (a sideways 16:9 monitor is 27% off)
MIN_FILL = 0.85                # contour area / quad area
CORNER_TRIM = 0.12             # ignore this fraction at each end of a side (rounded corners)
MIN_SPAN = 0.4                 # a side's edge points must cover 40% of its length
MIN_COVERAGE = 0.5             # half the outline must lie on image edges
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
    coverage: float = 0.0  # fraction of the outline backed by image edges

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


def is_upright(q: np.ndarray) -> bool:
    """True if the quad's long sides run within 45 degrees of vertical. Cards are
    held upright; a sideways art box or monitor would otherwise pass as a card."""
    v = ((q[3] - q[0]) + (q[2] - q[1])) / 2  # average left/right side direction
    return abs(float(v[1])) >= abs(float(v[0]))


def edge_coverage(dist: np.ndarray, q: np.ndarray, samples: int = 30) -> float:
    """Fraction of the quad's outline (rounded corners skipped) lying on an edge,
    given the distance transform of the edge map."""
    diag = float(np.linalg.norm(q[2] - q[0]))
    tol = max(2.0, 0.012 * diag)
    t = np.linspace(CORNER_TRIM, 1 - CORNER_TRIM, samples)[:, None]
    pts = np.concatenate([q[i] + t * (q[(i + 1) % 4] - q[i]) for i in range(4)])
    xi = np.clip(pts[:, 0].round().astype(int), 0, dist.shape[1] - 1)
    yi = np.clip(pts[:, 1].round().astype(int), 0, dist.shape[0] - 1)
    return float(np.mean(dist[yi, xi] < tol))


def _side_lines(pts, p0, p1, band: float, min_pts: int, k: int = 3, max_angle_deg: float = 20) -> list:
    """Up to k distinct well-supported lines roughly parallel to side p0->p1."""
    d = p1 - p0
    length = float(np.linalg.norm(d))
    u = d / length
    n = np.array([u[1], -u[0]], dtype=np.float32)
    rel = pts - p0
    t, s = rel @ u / length, rel @ n
    m = (t > CORNER_TRIM) & (t < 1 - CORNER_TRIM) & (np.abs(s) < band)
    sel, off, pos = pts[m], s[m], t[m]
    if len(sel) < min_pts:
        return []
    if len(sel) > RANSAC_MAX_PTS:
        idx = _RNG.choice(len(sel), RANSAC_MAX_PTS, replace=False)
        sel, off, pos = sel[idx], off[idx], pos[idx]
        min_pts = min(min_pts, RANSAC_MAX_PTS // 4)
    tol = max(1.0, band / 15)
    i1 = _RNG.integers(0, len(sel), RANSAC_ITERS * 2)
    i2 = _RNG.integers(0, len(sel), RANSAC_ITERS * 2)
    a, b = sel[i1], sel[i2]
    dd = b - a
    norm = np.linalg.norm(dd, axis=1)
    ok = (np.abs(pos[i1] - pos[i2]) > 0.2) & (norm > 0)
    ok &= np.abs(dd @ u) / np.maximum(norm, 1e-6) > np.cos(np.deg2rad(max_angle_deg))
    nrm = np.stack([dd[:, 1], -dd[:, 0]], axis=1) / np.maximum(norm, 1e-6)[:, None]
    inl = (np.abs(sel @ nrm.T - (a * nrm).sum(axis=1)) < tol) & ok
    counts = inl.sum(axis=0)
    lo = np.where(inl, pos[:, None], np.inf).min(axis=0)
    hi = np.where(inl, pos[:, None], -np.inf).max(axis=0)
    good = np.nonzero((counts >= min_pts) & (hi - lo >= MIN_SPAN))[0]
    mean_off = (inl * off[:, None]).sum(axis=0) / np.maximum(counts, 1)
    if not len(good):
        return []

    def distinct(order, limit):
        picked, offs = [], []
        for j in order:
            if any(abs(mean_off[j] - o) < tol * 1.5 for o in offs):  # small: the inner border is close
                continue
            offs.append(mean_off[j])
            picked.append(j)
            if len(picked) == limit:
                break
        return picked

    # The strongest lines, plus the outermost reasonably strong ones: text rows
    # inside the card can out-vote its outline, but the outline is further out.
    strongest = distinct(good[np.argsort(-counts[good])], k)
    fair = good[counts[good] >= 0.3 * counts[good].max()]
    outermost = distinct(fair[np.argsort(-mean_off[fair])], k)
    chosen = distinct(list(dict.fromkeys(strongest + outermost)), 2 * k)
    return [cv2.fitLine(sel[inl[:, j]], cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(4) for j in chosen]


def _score_quad(q: np.ndarray, fill: float, dist: np.ndarray, frame_area: float, method: str) -> Detection | None:
    """Score a portrait-ordered quad, or None if it can't be a card."""
    q_area = cv2.contourArea(q)
    if q_area <= 0 or not is_upright(q):
        return None
    aspect = quad_aspect(q)
    err = abs(np.log(aspect / CARD_ASPECT)) if aspect > 0 else 9.0
    if err > MAX_ASPECT_ERR:
        return None
    cover = edge_coverage(dist, q)
    if cover < MIN_COVERAGE:
        return None
    area_frac = q_area / frame_area
    score = area_frac * (1 - err / MAX_ASPECT_ERR * 0.5) * fill * cover
    return Detection(q, score, area_frac, aspect, fill, method, False, cover)


def _target_candidates(edge_pts: np.ndarray, box: np.ndarray, dist: np.ndarray, frame_area: float) -> list[Detection]:
    """Quads built from the best few lines near each side of the target box.
    Works even when the card's outline touches other things (head, shirt)."""
    band = 0.3 * min(_side(box, 0), _side(box, 1))
    per_side = [_side_lines(edge_pts, box[i], box[(i + 1) % 4], band, max(10, int(0.15 * _side(box, i)))) for i in range(4)]
    out = []

    def add(lines, method, penalty=1.0):
        corners = [_line_intersection(lines[i - 1], lines[i]) for i in range(4)]
        if any(c is None for c in corners):
            return
        q = np.array(corners, dtype=np.float32)
        if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
            return
        cand = _score_quad(order_corners(q), 1.0, dist, frame_area, method)
        if cand:
            cand.score *= penalty
            out.append(cand)

    if all(per_side):
        for combo in itertools.product(*per_side):
            add(list(combo), "target/lines")

    # One side is often invisible (a light shirt behind a silver border, a hand
    # over the edge). Infer it from the other three and the card's proportions.
    for missing in range(4):
        others = [i for i in range(4) if i != missing]
        if not all(per_side[i] for i in others):
            continue
        for combo in itertools.product(*(per_side[i] for i in others)):
            lines = dict(zip(others, combo))
            inferred = _infer_side(lines, missing)
            if inferred is not None:
                lines[missing] = inferred
                add([lines[i] for i in range(4)], "target/inferred", penalty=0.85)
    return out


def _infer_side(lines: dict, missing: int):
    """Line for side `missing` (0 top, 1 right, 2 bottom, 3 left), parallel to the
    opposite side, placed so the quad has card proportions."""
    opp = lines[(missing + 2) % 4]
    a, b = lines[(missing + 1) % 4], lines[(missing + 3) % 4]  # the two adjacent sides
    p1, p2 = _line_intersection(opp, a), _line_intersection(opp, b)
    if p1 is None or p2 is None:
        return None
    known = float(np.linalg.norm(p1 - p2))  # length of the opposite side
    other = known / CARD_ASPECT if missing in (0, 2) else known * CARD_ASPECT
    vx, vy, x, y = opp
    n = np.array([-vy, vx], dtype=np.float32)
    # point the normal from the opposite side towards the missing side
    mid_adj = (np.array(a[2:]) + np.array(b[2:])) / 2
    if np.dot(mid_adj - np.array([x, y]), n) < 0:
        n = -n
    px, py = np.array([x, y], dtype=np.float32) + n * other
    return np.array([vx, vy, px, py], dtype=np.float32)


# ---------------------------------------------------------------- coarse stage

def _canny(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), CANNY_LO, CANNY_HI)


def _binary_maps(gray: np.ndarray, edges: np.ndarray | None = None) -> list[tuple[str, np.ndarray]]:
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(_canny(gray) if edges is None else edges, cv2.MORPH_CLOSE, k5, iterations=2)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return [("canny", closed), ("otsu", otsu), ("otsu-inv", cv2.bitwise_not(otsu))]


def find_candidates(
    gray_small: np.ndarray,
    *,
    min_area_frac: float = MIN_AREA_FRAC,
    max_area_frac: float = MAX_AREA_FRAC,
    border_margin: float | None = None,
    target_box: np.ndarray | None = None,
) -> list[Detection]:
    """All plausible card quads in a downscaled grayscale image (proc coords).

    With `border_margin`, quads with a corner that close to the image border are
    dropped: when searching a crop, a card cut off by the crop edge would
    otherwise produce a fake straight side. With `target_box` (tl tr br bl, proc
    coords), quads built from lines near the box's sides are added too."""
    h, w = gray_small.shape
    frame_area = float(h * w)
    edges = _canny(gray_small)
    dist = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 3)
    out: list[Detection] = []
    for name, binary in _binary_maps(gray_small, edges):
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area_frac * frame_area:
                continue
            if cv2.contourArea(cv2.convexHull(cnt)) > max_area_frac * frame_area:
                continue
            box = order_corners(cv2.boxPoints(cv2.minAreaRect(cnt)))
            pts = cnt.reshape(-1, 2).astype(np.float32)
            q = fit_quad(pts, box, 0.15 * min(_side(box, 0), _side(box, 1)))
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
            cand = _score_quad(q, fill, dist, frame_area, f"{name}/{kind}")
            if cand:
                out.append(cand)
    if target_box is not None:
        ys, xs = np.nonzero(edges)
        out += _target_candidates(np.stack([xs, ys], axis=1).astype(np.float32), target_box, dist, frame_area)

    keep = []
    for d in out:
        q = d.corners
        if not min_area_frac <= d.area_frac <= max_area_frac:
            continue
        if border_margin is not None and (
            q[:, 0].min() < border_margin or q[:, 1].min() < border_margin
            or q[:, 0].max() > w - 1 - border_margin or q[:, 1].max() > h - 1 - border_margin
        ):
            continue
        keep.append(d)
    keep.sort(key=lambda d: d.score, reverse=True)
    return _prefer_outer(keep)


def _contains(outer: np.ndarray, inner: np.ndarray) -> bool:
    poly = outer.reshape(-1, 1, 2)
    return all(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in inner)


def _prefer_outer(cands: list[Detection]) -> list[Detection]:
    """A card's inner border is itself a card-shaped rectangle with crisp edges,
    so it can outscore the real outline. If the best candidate sits just inside
    another card-like candidate (up to 1.6x its area), promote the outer one."""
    if not cands:
        return cands
    best = cands[0]
    while True:
        outer = [
            d for d in cands
            if d is not best and best.area_frac < d.area_frac <= 1.6 * best.area_frac and _contains(d.corners, best.corners)
        ]
        if not outer:
            break
        best = max(outer, key=lambda d: d.score)
    return [best] + [d for d in cands if d is not best]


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


# ---------------------------------------------------------------- target box

TARGET_MARGIN = 0.15  # search this much beyond the target box on each side


@dataclass
class Target:
    """Card-shaped target box, as fractions of the frame: centre and height."""
    cx: float = 0.5
    cy: float = 0.55
    height: float = 0.8

    def box(self, w: int, h: int) -> tuple[float, float, float, float]:
        """Target box (x0, y0, x1, y1) in frame pixels, card proportions."""
        bh = self.height * h
        bw = bh * CARD_ASPECT
        return (self.cx * w - bw / 2, self.cy * h - bh / 2, self.cx * w + bw / 2, self.cy * h + bh / 2)

    def search_rect(self, w: int, h: int) -> tuple[int, int, int, int]:
        """Target box grown by TARGET_MARGIN and clipped to the frame."""
        x0, y0, x1, y1 = self.box(w, h)
        mx, my = (x1 - x0) * TARGET_MARGIN, (y1 - y0) * TARGET_MARGIN
        return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my)))


def detect_card(frame_bgr: np.ndarray, *, target: Target | None = None, return_debug: bool = False):
    """Best card detection in a BGR frame, or None.

    With a `target`, only the area around the target box is searched, the card
    must cover a good part of it, and cards cut off by the search edge are
    ignored. Returns `detection`, or `(detection, debug)` when return_debug is
    set, where debug has the edge map, candidate count and search rect."""
    h, w = frame_bgr.shape[:2]
    if target is not None:
        x0, y0, x1, y1 = target.search_rect(w, h)
        region = frame_bgr[y0:y1, x0:x1]
        kwargs = {"min_area_frac": 0.15, "max_area_frac": 0.97}
    else:
        x0, y0, x1, y1 = 0, 0, w, h
        region = frame_bgr
        kwargs = {}
    rh, rw = region.shape[:2]
    scale = PROC_WIDTH / max(rw, rh) if max(rw, rh) > PROC_WIDTH else 1.0
    small = cv2.resize(region, (round(rw * scale), round(rh * scale)), interpolation=cv2.INTER_AREA) if scale != 1 else region
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if target is not None:
        kwargs["border_margin"] = 0.01 * max(gray_small.shape)
        bx0, by0, bx1, by1 = target.box(w, h)
        box = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32)
        kwargs["target_box"] = ((box - [x0, y0]) * scale).astype(np.float32)
    cands = find_candidates(gray_small, **kwargs)

    det = None
    if cands:
        best = cands[0]
        quad = best.corners / scale + np.array([x0, y0], dtype=np.float32)
        refined = refine_quad(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), quad)
        det = Detection(
            order_corners(refined) if refined is not None else quad,
            best.score, best.area_frac, best.aspect, best.fill, best.method, refined is not None, best.coverage,
        )
    if not return_debug:
        return det
    return det, {"candidates": len(cands), "edges": _binary_maps(gray_small)[0][1], "search_rect": [x0, y0, x1, y1]}


def warp_card(frame_bgr: np.ndarray, corners: np.ndarray, size: tuple[int, int] = (CARD_W, CARD_H)) -> np.ndarray:
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(frame_bgr, m, (w, h), flags=cv2.INTER_LINEAR)


def sharpness(img_bgr: np.ndarray) -> float:
    """Variance of the Laplacian: higher is sharper. Webcam blur drops it a lot."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
