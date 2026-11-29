"""One scanning session per WebSocket connection: decode a JPEG frame, detect,
track, and build the JSON reply for the browser."""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, fields
from datetime import datetime

import cv2
import numpy as np

from .. import config
from . import sam_detect
from .detect import Target, detect_card, warp_card
from .tracker import CardTracker, TrackerConfig

RECORD_EVERY = 3  # when recording, keep every 3rd frame (~10 fps at 30 fps)


def data_url(img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


class ScanSession:
    def __init__(self) -> None:
        self.tracker = CardTracker()
        self.debug = False
        self.save_captures = False
        self.target: Target | None = Target()
        # "sam" (default when PyTorch is installed) or "classic" (edge/contour based)
        self.detector = "sam" if sam_detect.available() else "classic"
        self.recording: str | None = None  # folder under data/frames while recording
        self._frame_no = 0
        self._recorded = 0

    def settings(self) -> dict:
        return {
            "debug": self.debug,
            "save_captures": self.save_captures,
            "tracker": asdict(self.tracker.cfg),
            "target": asdict(self.target) if self.target else None,
            "detector": self.detector,
            "sam_available": sam_detect.available(),
            "recording": self.recording,
        }

    def configure(self, msg: dict) -> dict:
        """Apply settings from the browser: {"debug": bool, "save_captures": bool,
        "tracker": {...TrackerConfig fields}, "target": {cx, cy, height} | null,
        "record": bool, "reset": bool}."""
        if "debug" in msg:
            self.debug = bool(msg["debug"])
        if "save_captures" in msg:
            self.save_captures = bool(msg["save_captures"])
        if "target" in msg:
            t = msg["target"]
            self.target = None if t is None else Target(
                **{k: float(t.get(k, getattr(self.target or Target(), k))) for k in ("cx", "cy", "height")}
            )
        if msg.get("detector") in ("sam", "classic"):
            self.detector = msg["detector"] if msg["detector"] == "classic" or sam_detect.available() else "classic"
        if "record" in msg:
            if msg["record"] and not self.recording:
                self.recording = f"frames/{datetime.now():%Y%m%d-%H%M%S}"
                self._recorded = 0
                (config.DATA_DIR / self.recording).mkdir(parents=True, exist_ok=True)
            elif not msg["record"]:
                self.recording = None
        names = {f.name: f.type for f in fields(TrackerConfig)}
        for k, v in (msg.get("tracker") or {}).items():
            if k in names:
                setattr(self.tracker.cfg, k, int(v) if names[k] in ("int", int) else float(v))
        if msg.get("reset"):
            self.tracker.reset()
        return {"type": "settings", **self.settings()}

    def process(self, jpeg: bytes) -> dict:
        t0 = time.perf_counter()
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return {"type": "error", "message": "could not decode frame"}
        h, w = frame.shape[:2]
        self._frame_no += 1
        if self.recording and self._frame_no % RECORD_EVERY == 0:
            self._recorded += 1
            (config.DATA_DIR / self.recording / f"{self._recorded:05d}.jpg").write_bytes(jpeg)
            if self._recorded == 1:
                import json
                (config.DATA_DIR / self.recording / "settings.json").write_text(json.dumps(self.settings(), indent=1))

        use_sam = self.detector == "sam" and self.target is not None  # SAM needs the box to know where to look
        if use_sam:
            det, dbg = sam_detect.shared().detect(frame, self.target, return_debug=True)
        else:
            det, dbg = detect_card(frame, target=self.target, return_debug=True)
        if not self.debug:
            dbg = None
        up = self.tracker.update(frame, det)

        msg: dict = {
            "type": "frame",
            "frame_size": [w, h],
            "state": up.state.value,
            "seq": self.tracker.seq,
            "steady": round(up.steady, 2),
            "sharpness": None if up.sharpness is None else round(up.sharpness, 1),
            "change": None if up.change is None else round(up.change, 3),
            "detection": None,
            "lock": None,
            "detector": "sam" if use_sam else "classic",
            "target_box": [round(v, 1) for v in self.target.box(w, h)] if self.target else None,
            "recorded": self._recorded if self.recording else None,
        }
        if det is not None:
            msg["detection"] = {
                "corners": det.corners_list(),
                "method": det.method,
                "refined": det.refined,
                "area_frac": round(det.area_frac, 3),
                "aspect": round(det.aspect, 3),
                "fill": round(det.fill, 3),
                "coverage": round(det.coverage, 3),
            }
        if up.lock:
            saved = self._save(up.lock.warp, up.lock.seq) if self.save_captures else None
            msg["lock"] = {
                "seq": up.lock.seq,
                "sharpness": round(up.lock.sharpness, 1),
                "image": data_url(up.lock.warp, 90),
                "saved_as": saved,
            }
        if dbg is not None:
            msg["debug"] = {
                "candidates": dbg["candidates"],
                "search_rect": dbg["search_rect"],
                "edges": data_url(dbg["edges"], 70),
                "warp": data_url(warp_card(frame, det.corners, (315, 440)), 80) if det is not None else None,
            }
        msg["proc_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return msg

    @staticmethod
    def _save(warp: np.ndarray, seq: int) -> str:
        d = config.DATA_DIR / "captures"
        d.mkdir(parents=True, exist_ok=True)
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{seq:03d}.jpg"
        cv2.imwrite(str(d / name), warp, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return f"captures/{name}"
