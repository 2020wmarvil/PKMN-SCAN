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
from .detect import detect_card, warp_card
from .tracker import CardTracker, TrackerConfig


def data_url(img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


class ScanSession:
    def __init__(self) -> None:
        self.tracker = CardTracker()
        self.debug = False
        self.save_captures = False

    def settings(self) -> dict:
        return {"debug": self.debug, "save_captures": self.save_captures, "tracker": asdict(self.tracker.cfg)}

    def configure(self, msg: dict) -> dict:
        """Apply settings from the browser: {"debug": bool, "save_captures": bool,
        "tracker": {...TrackerConfig fields}, "reset": bool}."""
        if "debug" in msg:
            self.debug = bool(msg["debug"])
        if "save_captures" in msg:
            self.save_captures = bool(msg["save_captures"])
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

        if self.debug:
            det, dbg = detect_card(frame, return_debug=True)
        else:
            det, dbg = detect_card(frame), None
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
        }
        if det is not None:
            msg["detection"] = {
                "corners": det.corners_list(),
                "method": det.method,
                "refined": det.refined,
                "area_frac": round(det.area_frac, 3),
                "aspect": round(det.aspect, 3),
                "fill": round(det.fill, 3),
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
