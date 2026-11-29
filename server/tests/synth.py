"""Synthetic webcam scenes: a card-like image placed in random perspective
on a background. No copyrighted card art needed."""

from __future__ import annotations

import cv2
import numpy as np

from scanner.vision.detect import CARD_H, CARD_W

BACKGROUNDS = ("dark", "wood", "light", "cloth")


def make_card(rng: np.random.Generator, border=(200, 200, 196)) -> np.ndarray:
    """A 630x880 card-ish image: silver border, art box, text bars, noise."""
    card = np.full((CARD_H, CARD_W, 3), border, np.uint8)
    inner = rng.integers(120, 240, 3).tolist()
    cv2.rectangle(card, (26, 26), (CARD_W - 27, CARD_H - 27), inner, -1)
    # art box with blobs
    art = np.zeros((380, 560, 3), np.uint8)
    art[:] = rng.integers(0, 255, 3).tolist()
    for _ in range(25):
        c = rng.integers(0, 255, 3).tolist()
        cv2.circle(art, (int(rng.integers(0, 560)), int(rng.integers(0, 380))), int(rng.integers(10, 90)), c, -1)
    card[90:470, 35:595] = art
    cv2.rectangle(card, (35, 90), (594, 469), (60, 60, 60), 3)
    for y in range(500, 800, 40):  # "attack text"
        w = int(rng.integers(200, 540))
        cv2.rectangle(card, (50, y), (50 + w, y + 12), (40, 40, 40), -1)
    cv2.putText(card, "SYNTH", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    noise = rng.normal(0, 6, card.shape)
    return np.clip(card + noise, 0, 255).astype(np.uint8)


def make_background(rng: np.random.Generator, kind: str, size=(720, 1280)) -> np.ndarray:
    h, w = size
    if kind == "dark":
        bg = np.full((h, w, 3), (38, 36, 40), np.float32)
    elif kind == "light":
        bg = np.full((h, w, 3), (215, 218, 220), np.float32)
    elif kind == "wood":
        x = np.linspace(0, 40, w)
        stripes = (np.sin(x + rng.normal(0, 0.3, (h, 1)).cumsum(axis=0) * 0.05) * 18)[..., None]
        bg = np.array([45, 90, 140], np.float32) + stripes
    else:  # cloth: blurry mid-gray texture
        bg = cv2.GaussianBlur(rng.normal(110, 40, (h, w, 3)).astype(np.float32), (0, 0), 3)
    bg = bg + rng.normal(0, 5, (h, w, 3))
    return np.clip(bg, 0, 255).astype(np.uint8)


def random_card_quad(rng: np.random.Generator, size=(720, 1280), height_frac=(0.45, 0.85)) -> np.ndarray:
    """Portrait card corners (tl tr br bl) with rotation and perspective jitter,
    fully inside the frame."""
    h, w = size
    for _ in range(100):
        q = _random_quad(rng, h, w, height_frac)
        if q[:, 0].min() > 0.02 * w and q[:, 0].max() < 0.98 * w and q[:, 1].min() > 0.02 * h and q[:, 1].max() < 0.98 * h:
            return q
    raise RuntimeError("could not place card inside frame")


def _random_quad(rng, h, w, height_frac) -> np.ndarray:
    ch = rng.uniform(*height_frac) * h
    cw = ch * CARD_W / CARD_H
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.4, 0.6) * h
    rect = np.array([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
    a = np.deg2rad(rng.uniform(-25, 25))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = rect @ rot.T + [cx, cy]
    q += rng.normal(0, 0.03 * ch, q.shape)  # perspective-ish jitter
    return q.astype(np.float32)


def compose(card: np.ndarray, bg: np.ndarray, quad: np.ndarray, blur: float = 1.0, corner_radius: int = 30) -> np.ndarray:
    src = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, quad)
    h, w = bg.shape[:2]
    mask = np.zeros((CARD_H, CARD_W), np.uint8)
    r = corner_radius
    cv2.rectangle(mask, (r, 0), (CARD_W - 1 - r, CARD_H - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (CARD_W - 1, CARD_H - 1 - r), 255, -1)
    for x, y in ((r, r), (CARD_W - 1 - r, r), (r, CARD_H - 1 - r), (CARD_W - 1 - r, CARD_H - 1 - r)):
        cv2.circle(mask, (x, y), r, 255, -1)
    warped = cv2.warpPerspective(card, m, (w, h))
    wmask = cv2.warpPerspective(mask, m, (w, h)).astype(np.float32)[..., None] / 255
    out = bg.astype(np.float32) * (1 - wmask) + warped.astype(np.float32) * wmask
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_thumb(img: np.ndarray, quad: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A skin-coloured blob over the middle of one long edge, like a holding thumb."""
    out = img.copy()
    i = int(rng.choice([1, 3]))
    p = (quad[i] + quad[(i + 1) % 4]) / 2
    side = float(np.linalg.norm(quad[(i + 1) % 4] - quad[i]))
    cv2.ellipse(out, (int(p[0]), int(p[1])), (int(side * 0.07), int(side * 0.12)), 0, 0, 360, (120, 150, 205), -1)
    return out


def scene(seed: int, bg_kind: str = "dark", thumb: bool = False):
    rng = np.random.default_rng(seed)
    card = make_card(rng)
    bg = make_background(rng, bg_kind)
    quad = random_card_quad(rng)
    img = compose(card, bg, quad)
    if thumb:
        img = add_thumb(img, quad, rng)
    return img, quad, card


def facecam_scene(seed: int, thumb: bool = True, target=None):
    """Face-cam style frame: light room, two dark monitors, a head-sized blob,
    and a card held roughly inside the target box."""
    from scanner.vision.detect import Target
    rng = np.random.default_rng(seed)
    h, w = 720, 1280
    img = make_background(rng, "light", (h, w))
    # monitors: dark screens with light bezels
    for x in (560, 900):
        cv2.rectangle(img, (x - 6, 300 - 6), (x + 320 + 6, 480 + 6), (200, 200, 200), -1)
        cv2.rectangle(img, (x, 300), (x + 320, 480), (30, 30, 34), -1)
    cv2.ellipse(img, (420, 260), (150, 190), 0, 0, 360, (60, 70, 110), -1)  # head
    cv2.rectangle(img, (200, 520), (760, 720), (190, 185, 180), -1)          # shirt
    target = target or Target()
    x0, y0, x1, y1 = target.box(w, h)
    cw, ch = (x1 - x0) * rng.uniform(0.8, 0.95), (y1 - y0) * rng.uniform(0.8, 0.95)
    cx, cy = (x0 + x1) / 2 + rng.uniform(-0.05, 0.05) * cw, (y0 + y1) / 2 + rng.uniform(-0.05, 0.05) * ch
    a = np.deg2rad(rng.uniform(-8, 8))
    rect = np.array([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    quad = (rect @ rot.T + [cx, cy] + rng.normal(0, 0.015 * ch, (4, 2))).astype(np.float32)
    out = compose(make_card(rng), img, quad, blur=1.5)
    if thumb:
        out = add_thumb(out, quad, rng)
    return out, quad
