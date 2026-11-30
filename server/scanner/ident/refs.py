"""Reference images (the cached TCGdex scans) as one array, plus art groups.

Art groups: reprints often reuse the exact same art (Professor's Research,
Rescue Board, energies...). Those can't be told apart from the picture, so
for training they share one class, and the printing is chosen afterwards.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import config, db

REF_W, REF_H = 252, 352
SAME_ART = 0.95  # correlation of blurred 24x34 thumbnails above which two scans are "the same art"


def cache_dir() -> Path:
    return config.DATA_DIR / "ident"


def _load(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return cv2.resize(rgb, (REF_W, REF_H), interpolation=cv2.INTER_AREA)


def card_images() -> list[tuple[str, Path]]:
    """(card_id, image path) for every card with a cached image, in id order."""
    conn = db.connect()
    try:
        rows = conn.execute("SELECT id, set_id FROM cards ORDER BY id").fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        p = db.find_image(r["id"], r["set_id"])
        if p:
            out.append((r["id"], p))
    return out


def load_refs(rebuild: bool = False) -> tuple[list[str], np.ndarray]:
    """(ids, uint8 RGB array (N, REF_H, REF_W, 3)), cached as .npy in data/ident/."""
    d = cache_dir()
    d.mkdir(parents=True, exist_ok=True)
    arr_p, ids_p = d / "refs.npy", d / "refs_ids.json"
    items = card_images()
    ids = [i for i, _ in items]
    if not rebuild and arr_p.exists() and ids_p.exists() and json.loads(ids_p.read_text()) == ids:
        return ids, np.load(arr_p)
    with ThreadPoolExecutor(16) as ex:
        arr = np.stack(list(ex.map(lambda it: _load(it[1]), items)))
    np.save(arr_p, arr)
    ids_p.write_text(json.dumps(ids))
    return ids, arr


def thumbs(imgs: np.ndarray) -> np.ndarray:
    """Blurred, contrast-normalised 24x34 thumbnails as unit vectors."""
    t = np.stack([cv2.resize(cv2.GaussianBlur(i, (0, 0), 2), (24, 34), interpolation=cv2.INTER_AREA) for i in imgs])
    t = t.reshape(len(imgs), -1).astype(np.float32)
    t -= t.mean(1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6
    return t


def art_groups(imgs: np.ndarray, threshold: float = SAME_ART) -> np.ndarray:
    """Group label per image; images whose thumbnails correlate above `threshold` share a label."""
    t = thumbs(imgs)
    n = len(t)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(0, n, 512):
        s = t[i:i + 512] @ t.T
        for a, b in np.argwhere(s > threshold):
            a += i
            if a < b:
                parent[find(a)] = find(b)
    roots = [find(i) for i in range(n)]
    _, labels = np.unique(roots, return_inverse=True)
    return labels
