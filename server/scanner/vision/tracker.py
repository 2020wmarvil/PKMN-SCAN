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


@dataclass
class LockEvent:
    seq: int
    warp: np.ndarray  # flattened card, 630x880 BGR
    corners: np.ndarray
    sharpness: float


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


class CardTracker:
    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.cfg = config or TrackerConfig()
        self.state = State.SEARCHING
        self.seq = 0
        self._prev: np.ndarray | None = None
        self._steady = 0
        self._missing = 0
        self._locked_thumb: np.ndarray | None = None

    def reset(self) -> None:
        self.__init__(self.cfg)

    def update(self, frame_bgr: np.ndarray, det: Detection | None) -> TrackerUpdate:
        cfg = self.cfg
        if det is None:
            self._missing += 1
            self._steady = 0
            self._prev = None
            if self._missing >= cfg.lost_frames:
                self.state, self._locked_thumb = State.SEARCHING, None
            elif self.state == State.TRACKING:
                pass  # brief dropout while tracking: keep the state, lose steadiness
            return TrackerUpdate(self.state, None, 0.0, None, None, None)

        self._missing = 0
        corners = det.corners
        diag = float(np.linalg.norm(corners[2] - corners[0]))
        if self._prev is not None and np.max(np.linalg.norm(corners - self._prev, axis=1)) < cfg.steady_move * diag:
            self._steady += 1
        else:
            self._steady = 0
        self._prev = corners
        progress = min(1.0, self._steady / cfg.steady_frames)

        if self._steady < cfg.steady_frames:
            if self.state == State.SEARCHING:
                self.state = State.TRACKING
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

        self.seq += 1
        self.state = State.LOCKED
        self._locked_thumb = thumb
        lock = LockEvent(self.seq, warp, corners.copy(), sharp)
        return TrackerUpdate(self.state, det, 1.0, sharp, lock, change)
