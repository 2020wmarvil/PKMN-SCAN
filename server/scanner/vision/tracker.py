"""Decide when a card is held steady enough to scan, and when it changes.

States:
  SEARCHING  no card in view
  TRACKING   a card is in view but hasn't been steady and sharp long enough
  LOCKED     a card was captured (one `LockEvent`); stays locked until the card
             is removed or swapped for a different one

A swap is detected by comparing a tiny normalised thumbnail of the flattened
card with the one captured at lock time, so a new card slid in front of the
camera without leaving the frame empty still triggers a new lock. Removing a
card and showing it again also locks again (packs can contain duplicates).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import cv2
import numpy as np

from .detect import Detection, sharpness, warp_card


class State(str, Enum):
    SEARCHING = "searching"
    TRACKING = "tracking"
    LOCKED = "locked"


@dataclass
class TrackerConfig:
    steady_frames: int = 6        # consecutive steady frames needed to lock (~0.4s at 15 fps)
    steady_move: float = 0.012    # max corner movement per frame, as a fraction of the card diagonal
    min_sharpness: float = 8.0    # Laplacian variance of the flattened card. Real C920 cards: ~14 sharp, ~5 motion-blurred
    lost_frames: int = 5          # frames without a card before we call it removed
    change_threshold: float = 0.45  # thumbnail difference that means "different card"
    # Quick lock: when an identify function is given, identify every sharp frame
    # while tracking and lock as soon as `agree_frames` frames in a row name the
    # same card with at least `quick_confidence`, without waiting for steady_frames.
    agree_frames: int = 2
    quick_confidence: float = 0.85
    quick_move: float = 0.05      # corners may move this much per frame (fraction of diagonal) and still count


@dataclass
class LockEvent:
    seq: int
    warp: np.ndarray  # flattened card, 630x880 BGR
    corners: np.ndarray
    sharpness: float
    match: Any = None   # identify result that triggered a quick lock, if any
    quick: bool = False


@dataclass
class TrackerUpdate:
    state: State
    detection: Detection | None
    steady: float          # 0..1 progress towards a lock
    sharpness: float | None
    lock: LockEvent | None  # set only on the frame a card gets captured
    change: float | None    # thumbnail difference from the locked card, when measured


def thumbnail(warp_bgr: np.ndarray) -> np.ndarray:
    """32x45 grayscale, zero mean and unit variance: robust to lighting changes."""
    g = cv2.cvtColor(cv2.resize(warp_bgr, (32, 45), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def thumb_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


# identify(warp) -> (card key, confidence, full result)
IdentifyFn = Callable[[np.ndarray], "tuple[str, float, Any]"]


class CardTracker:
    def __init__(self, config: TrackerConfig | None = None, identify: IdentifyFn | None = None) -> None:
        self.cfg = config or TrackerConfig()
        self.identify = identify
        self._agree_key: str | None = None
        self._agree_n = 0
        self.state = State.SEARCHING
        self.seq = 0
        self._prev: np.ndarray | None = None
        self._steady = 0
        self._missing = 0
        self._locked_thumb: np.ndarray | None = None

    def reset(self) -> None:
        self.__init__(self.cfg, self.identify)

    def update(self, frame_bgr: np.ndarray, det: Detection | None) -> TrackerUpdate:
        cfg = self.cfg
        if det is None:
            self._missing += 1
            self._steady = 0
            self._prev = None
            self._agree_key, self._agree_n = None, 0
            if self._missing >= cfg.lost_frames:
                self.state, self._locked_thumb = State.SEARCHING, None
            elif self.state == State.TRACKING:
                pass  # brief dropout while tracking: keep the state, lose steadiness
            return TrackerUpdate(self.state, None, 0.0, None, None, None)

        self._missing = 0
        corners = det.corners
        diag = float(np.linalg.norm(corners[2] - corners[0]))
        move = np.inf if self._prev is None else float(np.max(np.linalg.norm(corners - self._prev, axis=1))) / max(diag, 1.0)
        self._steady = self._steady + 1 if move < cfg.steady_move else 0
        self._prev = corners
        progress = min(1.0, self._steady / cfg.steady_frames)

        if self._steady < cfg.steady_frames:
            if self.state == State.SEARCHING:
                self.state = State.TRACKING
            if self.state == State.TRACKING and self.identify is not None and move < cfg.quick_move:
                return self._try_quick(frame_bgr, det, progress)
            return TrackerUpdate(self.state, det, progress, None, None, None)

        warp = warp_card(frame_bgr, corners)
        sharp = sharpness(warp)
        thumb = thumbnail(warp)
        change = None
        if self.state == State.LOCKED:
            change = thumb_diff(thumb, self._locked_thumb)
            if change < cfg.change_threshold:
                return TrackerUpdate(self.state, det, 1.0, sharp, None, change)
            self.state = State.TRACKING  # a different card: capture it below

        if sharp < cfg.min_sharpness:
            return TrackerUpdate(self.state, det, progress, sharp, None, change)

        return self._lock(det, warp, sharp, thumb, change)

    def _lock(self, det, warp, sharp, thumb, change, match=None) -> TrackerUpdate:
        self.seq += 1
        self.state = State.LOCKED
        self._locked_thumb = thumb
        self._agree_key, self._agree_n = None, 0
        lock = LockEvent(self.seq, warp, det.corners.copy(), sharp, match, match is not None)
        return TrackerUpdate(self.state, det, 1.0, sharp, lock, change)

    def _try_quick(self, frame_bgr, det, progress) -> TrackerUpdate:
        """Identify this frame; lock if it agrees with the previous ones."""
        cfg = self.cfg
        warp = warp_card(frame_bgr, det.corners)
        sharp = sharpness(warp)
        if sharp < cfg.min_sharpness:
            self._agree_key, self._agree_n = None, 0
            return TrackerUpdate(self.state, det, progress, sharp, None, None)
        key, conf, match = self.identify(warp)
        if conf < cfg.quick_confidence:
            self._agree_key, self._agree_n = None, 0
        elif key == self._agree_key:
            self._agree_n += 1
        else:
            self._agree_key, self._agree_n = key, 1
        if self._agree_n >= cfg.agree_frames:
            return self._lock(det, warp, sharp, thumbnail(warp), None, match)
        return TrackerUpdate(self.state, det, max(progress, self._agree_n / cfg.agree_frames), sharp, None, None)
