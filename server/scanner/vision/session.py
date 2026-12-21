"""One scanning session per WebSocket connection: decode a JPEG frame, detect,
track, and build the JSON reply for the browser."""

from __future__ import annotations

import base64
import queue
import re
import shutil
import threading
import time
from dataclasses import asdict, fields
from datetime import datetime

import cv2
import numpy as np

from .. import config, db
from ..pricing import price_summary
from . import sam_detect
from .detect import Target, detect_card, warp_card
from .tracker import CardTracker, TrackerConfig

RECORD_EVERY = 3  # when recording, keep every 3rd frame (~10 fps at 30 fps)
# Whole-frame search: a candidate counts as a card when its nearest card scan is
# at least this similar. Real hand-held captures score 0.75-0.83.
VERIFY_SIMILARITY = 0.6
# Each lock saves its frames to data/scans/<scan_id>/: the lock image plus every
# SCAN_EVERY-th frame while the card stays in view, up to SCAN_FRAMES. Labels are
# added when the UI records the pull (packs.py). Card crops only, never the face.
SCAN_EVERY = 2
SCAN_FRAMES = 24
SCAN_SIZE = (252, 352)
SCAN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9]{3}$")
DISCARD = "<discard>"


def data_url(img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


class ScanSession:
    def __init__(self) -> None:
        self.tracker = CardTracker()
        self.debug = False
        self.save_captures = False
        self.keep_scans = True
        self._scan: dict | None = None  # {"id", "seq", "n", "frames"} for the card in view
        # Optional on-screen target box. Off by default: SAM searches the whole frame
        # and then follows the card (see sam_detect.py).
        self.target: Target | None = None
        self._track: np.ndarray | None = None  # card corners in the previous frame
        # "sam" (default when PyTorch is installed) or "classic" (edge/contour based)
        self.detector = "sam" if sam_detect.available() else "classic"
        self.recording: str | None = None  # folder under data/frames while recording
        self._frame_no = 0
        self._recorded = 0
        # set id -> number of confidently identified cards from it in the current pack;
        # used to pick between reprints with identical art
        self.pack_sets: dict[str, float] = {}
        self.identify = _ident_ready()
        self.tracker.identify = self._quick_identify if self.identify else None

    def settings(self) -> dict:
        return {
            "debug": self.debug,
            "save_captures": self.save_captures,
            "keep_scans": self.keep_scans,
            "tracker": asdict(self.tracker.cfg),
            "target": asdict(self.target) if self.target else None,
            "detector": self.detector,
            "sam_available": sam_detect.available(),
            "recording": self.recording,
            "identify": self.identify,
            "pack_sets": self.pack_sets,
        }

    def configure(self, msg: dict) -> dict:
        """Apply settings from the browser: {"debug": bool, "save_captures": bool,
        "tracker": {...TrackerConfig fields}, "target": {cx, cy, height} | null,
        "record": bool, "reset": bool, "new_pack": bool, "identify": bool}."""
        if "debug" in msg:
            self.debug = bool(msg["debug"])
        if "save_captures" in msg:
            self.save_captures = bool(msg["save_captures"])
        if "keep_scans" in msg:
            self.keep_scans = bool(msg["keep_scans"])
        if isinstance(msg.get("discard_scan"), str):
            # the UI skipped this lock (same card again): drop its frames
            if self._scan and self._scan["id"] == msg["discard_scan"]:
                self._scan = None
            if SCAN_ID.match(msg["discard_scan"]):
                _queue_write(DISCARD, msg["discard_scan"], None)
        if isinstance(msg.get("pack_sets"), dict):
            # the UI owns the pack (and corrections), so it can set the pack's sets
            self.pack_sets = {str(k): float(v) for k, v in msg["pack_sets"].items()}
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
        if "identify" in msg:
            self.identify = bool(msg["identify"]) and _ident_ready()
            self.tracker.identify = self._quick_identify if self.identify else None
        if msg.get("reset"):
            self.tracker.reset()
            self._track = None
        if msg.get("reset") or msg.get("new_pack"):
            self.pack_sets = {}
        return {"type": "settings", **self.settings()}

    def process(self, jpeg: bytes) -> dict:
        t0 = time.perf_counter()
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return {"type": "error", "message": "could not decode frame"}
        h, w = frame.shape[:2]
        timing = {"decode": (time.perf_counter() - t0) * 1000}
        self._frame_no += 1
        if self.recording and self._frame_no % RECORD_EVERY == 0:
            self._recorded += 1
            (config.DATA_DIR / self.recording / f"{self._recorded:05d}.jpg").write_bytes(jpeg)
            if self._recorded == 1:
                import json
                (config.DATA_DIR / self.recording / "settings.json").write_text(json.dumps(self.settings(), indent=1))

        use_sam = self.detector == "sam" and sam_detect.available()
        t1 = time.perf_counter()
        if use_sam:
            det, dbg = self._detect_sam(frame)
        else:
            det, dbg = detect_card(frame, target=self.target, return_debug=True)
        mode = (dbg or {}).get("mode") if use_sam else None
        if not self.debug:
            dbg = None
        t2 = time.perf_counter()
        timing["detect"] = (t2 - t1) * 1000
        up = self.tracker.update(frame, det)
        timing["track"] = (time.perf_counter() - t2) * 1000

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
            "mode": mode,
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
            scan_id = self._start_scan(up.lock) if self.keep_scans else None
            msg["lock"] = {
                "seq": up.lock.seq,
                "scan_id": scan_id,
                "sharpness": round(up.lock.sharpness, 1),
                "image": data_url(up.lock.warp, 90),
                "saved_as": saved,
                "quick": up.lock.quick,
                "match": self._identify(up.lock.warp, up.lock.match) if self.identify else None,
            }
        elif self._scan and det is not None and up.state.value == "locked" and self.tracker.seq == self._scan["seq"]:
            self._scan_frame(frame, det)
        if dbg is not None:
            msg["debug"] = {
                "candidates": dbg["candidates"],
                "search_rect": dbg["search_rect"],
                "edges": data_url(dbg["edges"], 70),
                "warp": data_url(warp_card(frame, det.corners, (315, 440)), 80) if det is not None else None,
            }
        msg["proc_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        msg["timing"] = {k: round(v, 1) for k, v in timing.items()}
        return msg

    def _detect_sam(self, frame: np.ndarray):
        """Box: search the box. No box: follow the card from the last frame; if it
        isn't there (or there was none), search the whole frame and keep only a
        candidate the identifier recognises as a real card."""
        sam = sam_detect.shared()
        if self.target is not None:
            return sam.detect(frame, self.target, return_debug=True)
        if self._track is not None:
            det, dbg = sam.detect(frame, track=self._track, return_debug=True)
            if det is not None:
                self._track = det.corners
                return det, dbg
        det, dbg = sam.detect(frame, return_debug=True)
        if det is not None and self.identify:
            det = self._verify([det] + det.alternatives, frame)
        self._track = det.corners if det is not None else None
        return det, dbg

    def _verify(self, candidates, frame: np.ndarray):
        """The first candidate that looks like a real card (a poster or picture frame
        won't be close to any card scan), or None."""
        from ..ident import identify

        for c in candidates:
            m = identify.shared().identify(warp_card(frame, c.corners, (252, 352)), self.pack_sets)
            if m.art_similarity >= VERIFY_SIMILARITY:
                return c
        return None

    def _quick_identify(self, warp: np.ndarray):
        """For the tracker's quick lock: frames must agree on the art."""
        from ..ident import identify

        t0 = time.perf_counter()
        m = identify.shared().identify(warp, self.pack_sets)
        m.ms = (time.perf_counter() - t0) * 1000
        return m.art_key, m.art_confidence, m

    def _identify(self, warp: np.ndarray, m=None) -> dict | None:
        """Final match for a lock (reuses the quick-lock match when there is one)."""
        from ..ident import identify

        t0 = time.perf_counter()
        if m is None:
            m = identify.shared().identify(warp, self.pack_sets)
            m.ms = (time.perf_counter() - t0) * 1000
        # Learn the pack's set from confident matches that didn't lean on the pack itself.
        if m.confidence >= 0.8 and m.printing_reason != identify.REASON_PACK:
            s = identify.set_of(m.card_id)
            self.pack_sets[s] = self.pack_sets.get(s, 0) + 1
        out = m.to_dict()
        out["card"] = card_info(m.card_id)
        out["alternatives"] = [{"card_id": c, "p": round(p, 4), "name": (card_info(c) or {}).get("name")} for c, p in m.alternatives]
        out["pack_sets"] = dict(self.pack_sets)
        out["ms"] = round(m.ms, 1)
        return out

    def _start_scan(self, lock) -> str:
        now = datetime.now()
        scan_id = f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}"
        self._scan = {"id": scan_id, "seq": lock.seq, "n": 0, "frames": 0}
        _queue_write("lock", scan_id, lock.warp.copy())
        return scan_id

    def _scan_frame(self, frame: np.ndarray, det) -> None:
        sc = self._scan
        sc["n"] += 1
        if sc["n"] % SCAN_EVERY or sc["frames"] >= SCAN_FRAMES:
            return
        sc["frames"] += 1
        _queue_write(f"{sc['frames']:02d}", sc["id"], warp_card(frame, det.corners, SCAN_SIZE))

    @staticmethod
    def _save(warp: np.ndarray, seq: int) -> str:
        d = config.DATA_DIR / "captures"
        d.mkdir(parents=True, exist_ok=True)
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{seq:03d}.jpg"
        cv2.imwrite(str(d / name), warp, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return f"captures/{name}"


def _write_scans(q: "queue.Queue") -> None:
    """Background writer so saving frames never slows the scan loop."""
    while True:
        name, scan_id, img = q.get()
        try:
            d = config.DATA_DIR / "scans" / scan_id
            if name == DISCARD:
                shutil.rmtree(d, ignore_errors=True)
                continue
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        except Exception as e:  # noqa: BLE001 - a failed write must not kill the writer
            print("scan write failed:", e)
        finally:
            q.task_done()


_writer: "queue.Queue" = queue.Queue(maxsize=512)
threading.Thread(target=_write_scans, args=(_writer,), daemon=True, name="scan-writer").start()


def _queue_write(name: str, scan_id: str, img: np.ndarray) -> None:
    try:
        _writer.put_nowait((name, scan_id, img))
    except queue.Full:
        pass  # disk can't keep up: drop the frame rather than stall the scan


def wait_for_writes() -> None:
    """Block until queued scan frames are on disk (tests)."""
    _writer.join()


def _ident_ready() -> bool:
    try:
        from ..ident import identify
    except ImportError:
        return False
    return identify.shared().ready()


def card_info(card_id: str) -> dict | None:
    """What the UI needs about a matched card, from the local cache only (no network
    on the scan path; /api/cards/{id} refreshes prices)."""
    conn = db.connect()
    try:
        row = db.get_card(conn, card_id)
    finally:
        conn.close()
    if not row:
        return None
    c = row["card"]
    with_set = db.connect()
    try:
        set_row = db.get_set(with_set, c.get("set", {}).get("id", ""))
    finally:
        with_set.close()
    sd = (set_row or {}).get("data") or c.get("set") or {}
    keep = ("category", "illustrator", "hp", "types", "stage", "evolveFrom", "trainerType", "energyType",
            "attacks", "abilities", "effect", "weaknesses", "resistances", "retreat", "regulationMark",
            "dexId", "description", "suffix", "item")
    return {
        "id": card_id,
        "name": c.get("name"),
        "number": c.get("localId"),
        "set_id": c.get("set", {}).get("id"),
        "set_name": c.get("set", {}).get("name"),
        "set_total": (sd.get("cardCount") or c.get("set", {}).get("cardCount") or {}).get("official"),
        "set_code": (sd.get("abbreviation") or {}).get("official"),
        "series": (sd.get("serie") or {}).get("name"),
        "release_date": sd.get("releaseDate"),
        "rarity": c.get("rarity"),
        "image_url": f"/api/cards/{card_id}/image",
        "price": price_summary(c.get("pricing")),
        "details": {k: c[k] for k in keep if c.get(k) is not None},
        "fetched_at": row["fetched_at"],
    }
