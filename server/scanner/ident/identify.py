"""Identify a flattened card capture.

1. Art: embed the capture (and the capture turned 180 degrees, for a card held
   upside down) and find the nearest card scans in the index.
2. Printing: reprints with identical art form one art group. Within the group,
   pick the printing by (a) the session's set (every card in a booster pack
   comes from one set) and (b) comparing the set code / collector number strip
   at the bottom left, blurred to match the capture.

Confidence is the softmax weight of the winning art group among the nearest
neighbours, times the printing confidence when there is more than one printing.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from .. import db

ART_TEMP = 0.03  # softmax temperature over cosine similarity
TOP_K = 20
# Bottom-left strip with the set code and collector number, as fractions of the card.
STRIP = (0.05, 0.935, 0.34, 0.972)
STRIP_SHIFT = 0.05  # search +/- this fraction of the card height for warp misalignment
STRIP_MARGIN = 0.03  # strip NCC lead needed to overrule the session's set
# The strip only counts as evidence when it matches well at all: on a blurry
# capture every printing scores about the same and the lead is noise.
STRIP_GOOD = 0.85
STRIP_USELESS = 0.6
REASON_PACK = "same set as the rest of this pack"


@dataclass
class Match:
    card_id: str
    confidence: float
    art_similarity: float
    flipped: bool
    printings: list[str] = field(default_factory=list)  # all printings with this art
    printing_scores: dict[str, float] = field(default_factory=dict)
    printing_reason: str = "only printing"
    alternatives: list[tuple[str, float]] = field(default_factory=list)  # other art groups
    art_confidence: float = 1.0  # how sure we are of the art, ignoring which printing
    art_key: str = ""            # same for every printing with this art
    ms: float = 0.0              # time taken, filled in by the caller

    def to_dict(self) -> dict:
        return {
            "card_id": self.card_id,
            "confidence": round(self.confidence, 4),
            "art_confidence": round(self.art_confidence, 4),
            "art_similarity": round(self.art_similarity, 4),
            "flipped": self.flipped,
            "printings": self.printings,
            "printing_scores": {k: round(v, 4) for k, v in self.printing_scores.items()},
            "printing_reason": self.printing_reason,
            "alternatives": [[c, round(p, 4)] for c, p in self.alternatives],
        }


def set_of(card_id: str) -> str:
    return card_id.rsplit("-", 1)[0]


def _norm(a: np.ndarray) -> np.ndarray:
    a = cv2.GaussianBlur(a, (0, 0), 2.5)
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


@lru_cache(maxsize=256)
def _ref_gray(card_id: str) -> np.ndarray | None:
    conn = db.connect()
    try:
        row = conn.execute("SELECT set_id FROM cards WHERE id = ?", (card_id,)).fetchone()
    finally:
        conn.close()
    path = db.find_image(card_id, row["set_id"]) if row else None
    if not path:
        return None
    from PIL import Image

    with Image.open(path) as im:
        g = np.asarray(im.convert("L"))
    return cv2.resize(g, (630, 880), interpolation=cv2.INTER_AREA).astype(np.float32)


def strip_score(capture_gray: np.ndarray, card_id: str) -> float:
    """Best normalised correlation of the capture's set code / number strip with the
    reference's, searching shifts of up to STRIP_SHIFT (the warp can be a few
    percent off). capture_gray is the flattened card, 630x880."""
    ref = _ref_gray(card_id)
    if ref is None:
        return 0.0
    h, w = ref.shape
    x0, y0, x1, y1 = int(STRIP[0] * w), int(STRIP[1] * h), int(STRIP[2] * w), int(STRIP[3] * h)
    cap = cv2.GaussianBlur(cv2.resize(capture_gray, (w, h))[y0:y1, x0:x1], (0, 0), 2.5)
    sh = int(STRIP_SHIFT * h)
    region = cv2.GaussianBlur(ref[max(0, y0 - sh):min(h, y1 + sh), max(0, x0 - sh):min(w, x1 + sh)], (0, 0), 2.5)
    return float(cv2.matchTemplate(region, cap, cv2.TM_CCOEFF_NORMED).max())


class Identifier:
    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._lock = threading.Lock()
        self._model = None
        self._vecs = None

    def ready(self) -> bool:
        from .index import index_path
        from .train import CHECKPOINT
        from .. import config

        return index_path().exists() and (config.MODELS_DIR / CHECKPOINT).exists()

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch

            from .index import index_path, load_model

            data = np.load(index_path())
            self.ids = [str(i) for i in data["ids"]]
            self.groups = data["groups"]
            self._vecs = torch.from_numpy(data["vecs"]).to(self.device)
            self._model = load_model(self.device)
            self._members: dict[int, list[str]] = {}
            for cid, g in zip(self.ids, self.groups):
                self._members.setdefault(int(g), []).append(cid)

    def _embed(self, rgb_batch: np.ndarray):
        import torch

        from .model import resize_batch

        x = torch.from_numpy(rgb_batch).to(self.device).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            return self._model(resize_batch(x)).float()

    def identify(self, warp_bgr: np.ndarray, session_sets: dict[str, float] | None = None) -> Match:
        """warp_bgr: the flattened card (any size, card proportions).
        session_sets: set id -> weight of evidence that this pack is from that set."""
        self.load()
        rgb = cv2.cvtColor(cv2.resize(warp_bgr, (252, 352), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        batch = np.stack([rgb, rgb[::-1, ::-1]]).copy()
        with self._lock:
            q = self._embed(batch)
            sims = (q @ self._vecs.T).cpu().numpy()
        flipped = bool(sims[1].max() > sims[0].max())
        s = sims[1 if flipped else 0]
        top = np.argsort(-s)[:TOP_K]

        # softmax over neighbours, summed per art group
        w = np.exp((s[top] - s[top[0]]) / ART_TEMP)
        w /= w.sum()
        group_p: dict[int, float] = {}
        group_best: dict[int, int] = {}
        for i, p in zip(top, w):
            g = int(self.groups[i])
            group_p[g] = group_p.get(g, 0.0) + float(p)
            group_best.setdefault(g, i)
        ranked = sorted(group_p.items(), key=lambda kv: -kv[1])
        g0, p_art = ranked[0]
        printings = sorted(self._members[g0])

        card_id, p_print, reason, scores = self.ids[group_best[g0]], 1.0, "only printing", {}
        if len(printings) > 1:
            card_id, p_print, reason, scores = self._pick_printing(warp_bgr, flipped, printings, session_sets or {})

        alts = [(self.ids[group_best[g]], p) for g, p in ranked[1:4]]
        return Match(card_id, p_art * p_print, float(s[top[0]]), flipped, printings, scores, reason, alts, p_art, printings[0])

    def _pick_printing(self, warp_bgr, flipped, printings, session_sets):
        gray = cv2.cvtColor(cv2.resize(warp_bgr, (630, 880)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if flipped:
            gray = gray[::-1, ::-1].copy()
        scores = {c: strip_score(gray, c) for c in printings}
        by_strip = sorted(printings, key=lambda c: -scores[c])
        lead = scores[by_strip[0]] - scores[by_strip[1]]
        in_session = [c for c in printings if session_sets.get(set_of(c), 0) > 0]
        if in_session:
            best_session = max(in_session, key=lambda c: (session_sets[set_of(c)], scores[c]))
            if best_session == by_strip[0] or scores[by_strip[0]] - scores[best_session] < STRIP_MARGIN:
                return best_session, 0.95, REASON_PACK, scores
        # strip only: a 0.05 lead on a good match ~ certain; a poor match ~ a coin toss
        n = len(printings)
        quality = float(np.clip((scores[by_strip[0]] - STRIP_USELESS) / (STRIP_GOOD - STRIP_USELESS), 0, 1))
        p = float(min(0.95, 1 / n + min(1.0, lead / 0.05) * quality * (1 - 1 / n)))
        reason = "set code / number strip" if quality > 0 else "guess: the set code is unreadable, scan another card from this pack"
        return by_strip[0], p, reason, scores


_shared: Identifier | None = None


def shared() -> Identifier:
    global _shared
    if _shared is None:
        _shared = Identifier()
    return _shared
