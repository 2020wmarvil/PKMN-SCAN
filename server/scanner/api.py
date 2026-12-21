"""Local HTTP API.

    uv run uvicorn scanner.api:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, packs
from .pricing import price_summary
from .tcgdex import NotFound, TCGdex, TCGdexError
from .vision import sam_detect
from .vision.session import ScanSession, card_info

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
APP_DIR = STATIC_DIR / "app"  # the built UI (web/, `npm run build`)
# Windows can map .js to text/plain in the registry, and browsers refuse module
# scripts served that way.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.connect().close()  # create the schema
    # Short retry budget: a scan should never hang for long on a TCGdex outage.
    app.state.tcgdex = TCGdex(concurrency=4, max_retries=3, timeout=15)
    if sam_detect.available() and config.PRELOAD_MODELS:
        # Load MobileSAM in the background so the first scan doesn't stall.
        threading.Thread(target=sam_detect.shared()._predictor, daemon=True).start()
        from .ident import identify

        if identify.shared().ready():
            threading.Thread(target=identify.shared().load, daemon=True).start()
    yield
    await app.state.tcgdex.aclose()


app = FastAPI(title="Pokemon Card Scanner", lifespan=lifespan)


def _is_stale(fetched_at: str) -> bool:
    age = datetime.now(timezone.utc) - datetime.fromisoformat(fetched_at)
    return age > timedelta(hours=config.PRICE_MAX_AGE_HOURS)


@app.get("/api/health")
def health():
    conn = db.connect()
    try:
        return {"ok": True, **db.counts(conn)}
    finally:
        conn.close()


@app.get("/api/sets")
def sets():
    conn = db.connect()
    try:
        return db.list_sets(conn)
    finally:
        conn.close()


@app.get("/api/search")
def search(q: str = Query(min_length=1), limit: int = Query(25, le=100)):
    conn = db.connect()
    try:
        return db.search_cards(conn, q, limit)
    finally:
        conn.close()


@app.get("/api/cards/{card_id}")
async def card(card_id: str, refresh: bool = False):
    """Card details plus prices. Prices older than PRICE_MAX_AGE_HOURS are re-fetched;
    if TCGdex is down, the cached copy is returned with `stale: true`."""
    conn = db.connect()
    try:
        cached = db.get_card(conn, card_id)
        stale = cached is None or refresh or _is_stale(cached["fetched_at"])
        refresh_error = None
        if stale:
            try:
                fresh = await app.state.tcgdex.card(card_id)
                if cached is None and not db.get_set(conn, fresh["set"]["id"]):
                    db.upsert_set(conn, await app.state.tcgdex.set(fresh["set"]["id"]))
                db.upsert_card(conn, fresh)
                conn.commit()
                cached = db.get_card(conn, card_id)
                stale = False
            except NotFound:
                if cached is None:
                    raise HTTPException(404, f"Unknown card {card_id}")
            except TCGdexError as e:
                refresh_error = str(e)
                if cached is None:
                    raise HTTPException(503, f"TCGdex unavailable and {card_id} is not cached")

        c = cached["card"]
        set_row = db.get_set(conn, c["set"]["id"])
        return {
            "card": c,
            "set": set_row["data"] if set_row else c.get("set"),
            "price": price_summary(c.get("pricing")),
            "history": db.price_history(conn, card_id),
            "fetched_at": cached["fetched_at"],
            "stale": stale,
            "refresh_error": refresh_error,
            "image_url": f"/api/cards/{card_id}/image",
        }
    finally:
        conn.close()


@app.get("/api/cards/{card_id}/info")
async def card_details(card_id: str, refresh: bool = False):
    """The same card summary a scan returns (see session.card_info). With refresh,
    prices older than PRICE_MAX_AGE_HOURS are re-fetched first."""
    if refresh:
        try:
            await card(card_id)
        except HTTPException as e:
            if e.status_code == 404:
                raise
    info = card_info(card_id)
    if info is None:
        raise HTTPException(404, f"Unknown card {card_id}")
    return info


@app.get("/api/cards/{card_id}/image")
def card_image(card_id: str):
    conn = db.connect()
    try:
        row = conn.execute("SELECT set_id FROM cards WHERE id = ?", (card_id,)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(404, f"Unknown card {card_id}")
    path = db.find_image(card_id, row["set_id"])
    if not path:
        raise HTTPException(404, "Image not cached (run the sync, or TCGdex has none for this card)")
    return FileResponse(path, media_type="image/png" if path.suffix == ".png" else "image/webp")


# ---------------------------------------------------------------- packs

class PullIn(BaseModel):
    card_id: str
    variant: str | None = None
    confidence: float | None = None
    scan_id: str | None = None


class PullEdit(BaseModel):
    card_id: str | None = None
    variant: str | None = None
    variant_by_user: bool = True  # False when the UI re-guesses it after a card change


class FinishIn(BaseModel):
    total_usd: float | None = None


def _db():
    return db.connect()


@app.get("/api/packs")
def list_packs(limit: int = Query(50, le=500)):
    conn = _db()
    try:
        return packs.list_packs(conn, limit)
    finally:
        conn.close()


@app.post("/api/packs")
def new_pack():
    conn = _db()
    try:
        return packs.new_pack(conn)
    finally:
        conn.close()


@app.get("/api/packs/latest")
def latest_pack():
    conn = _db()
    try:
        return packs.latest_pack(conn)
    finally:
        conn.close()


@app.get("/api/packs/{pack_id}")
def get_pack(pack_id: int):
    conn = _db()
    try:
        p = packs.get_pack(conn, pack_id)
    finally:
        conn.close()
    if not p:
        raise HTTPException(404, "No such pack")
    return p


@app.post("/api/packs/{pack_id}/finish")
def finish_pack(pack_id: int, body: FinishIn):
    conn = _db()
    try:
        p = packs.finish_pack(conn, pack_id, body.total_usd)
    finally:
        conn.close()
    if not p:
        raise HTTPException(404, "No such pack")
    return p


@app.post("/api/packs/{pack_id}/pulls")
def add_pull(pack_id: int, body: PullIn):
    conn = _db()
    try:
        if not packs.get_pack(conn, pack_id):
            raise HTTPException(404, "No such pack")
        return packs.add_pull(conn, pack_id, body.card_id, body.variant, body.confidence, body.scan_id)
    finally:
        conn.close()


@app.patch("/api/pulls/{pull_id}")
def edit_pull(pull_id: int, body: PullEdit):
    conn = _db()
    try:
        p = packs.update_pull(conn, pull_id, card_id=body.card_id, variant=body.variant,
                              variant_set="variant" in body.model_fields_set, by_user=body.variant_by_user)
    finally:
        conn.close()
    if not p:
        raise HTTPException(404, "No such pull")
    return p


@app.delete("/api/pulls/{pull_id}")
def delete_pull(pull_id: int):
    conn = _db()
    try:
        if not packs.delete_pull(conn, pull_id):
            raise HTTPException(404, "No such pull")
    finally:
        conn.close()
    return {"ok": True}


# ---------------------------------------------------------------- pages

@app.get("/", include_in_schema=False)
def root():
    if (APP_DIR / "index.html").exists():
        return FileResponse(APP_DIR / "index.html")
    return HTMLResponse(
        "<p style='font-family:sans-serif'>The UI isn't built yet: run <code>npm install</code> and "
        "<code>npm run build</code> in <code>web/</code>, or <code>npm run dev</code> for the dev server. "
        "<a href='/debug'>Debug page</a></p>"
    )


# check_dir=False: the UI can be built while the server is running
app.mount("/assets", StaticFiles(directory=APP_DIR / "assets", check_dir=False), name="assets")


@app.get("/debug", include_in_schema=False)
def debug_page():
    return FileResponse(STATIC_DIR / "debug.html")


@app.websocket("/ws/scan")
async def ws_scan(ws: WebSocket):
    """Browser sends JPEG frames as binary messages and settings as JSON text.
    Each frame gets one JSON reply, so the browser sends the next frame only
    after the reply arrives (natural backpressure)."""
    await ws.accept()
    session = ScanSession()
    await ws.send_json({"type": "settings", **session.settings()})
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                reply = await asyncio.to_thread(session.process, msg["bytes"])
            elif msg.get("text"):
                try:
                    reply = session.configure(json.loads(msg["text"]))
                except (ValueError, TypeError) as e:
                    reply = {"type": "error", "message": f"bad settings: {e}"}
            else:
                continue
            await ws.send_json(reply)
    except WebSocketDisconnect:
        pass
