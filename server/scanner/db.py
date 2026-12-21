"""SQLite cache of sets, cards, prices and daily price snapshots."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .pricing import tcgplayer_variants

SCHEMA = """
CREATE TABLE IF NOT EXISTS sets (
    id             TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    series_id      TEXT,
    series_name    TEXT,
    release_date   TEXT,
    official_count INTEGER,
    total_count    INTEGER,
    logo           TEXT,
    symbol         TEXT,
    data           TEXT NOT NULL,
    synced_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cards (
    id          TEXT PRIMARY KEY,
    set_id      TEXT NOT NULL REFERENCES sets(id),
    local_id    TEXT NOT NULL,
    name        TEXT NOT NULL,
    category    TEXT,
    rarity      TEXT,
    illustrator TEXT,
    hp          INTEGER,
    image_base  TEXT,
    data        TEXT NOT NULL,
    pricing     TEXT,
    fetched_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS cards_set ON cards(set_id);
CREATE INDEX IF NOT EXISTS cards_name ON cards(name COLLATE NOCASE);

-- One TCGplayer row per card, day and variant, so we build our own USD history.
CREATE TABLE IF NOT EXISTS price_snapshots (
    card_id TEXT NOT NULL REFERENCES cards(id),
    day     TEXT NOT NULL,
    variant TEXT NOT NULL,
    market  REAL,
    low     REAL,
    mid     REAL,
    high    REAL,
    PRIMARY KEY (card_id, day, variant)
);

-- Session history: each opened pack and the cards pulled from it (see packs.py).
CREATE TABLE IF NOT EXISTS packs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    total_usd   REAL
);

CREATE TABLE IF NOT EXISTS pulls (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    pack_id             INTEGER NOT NULL REFERENCES packs(id) ON DELETE CASCADE,
    slot                INTEGER NOT NULL,
    card_id             TEXT NOT NULL,      -- final card (after any correction)
    matched_card_id     TEXT NOT NULL,      -- what the scanner said
    corrected           INTEGER NOT NULL DEFAULT 0,
    variant             TEXT,
    variant_set_by_user INTEGER NOT NULL DEFAULT 0,
    confidence          REAL,
    scan_id             TEXT,               -- data/scans/<scan_id>/ holds its frames
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS pulls_pack ON pulls(pack_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def upsert_set(conn: sqlite3.Connection, s: dict, series: dict | None = None) -> None:
    serie = s.get("serie") or series or {}
    counts = s.get("cardCount") or {}
    slim = {k: v for k, v in s.items() if k != "cards"}
    conn.execute(
        """INSERT INTO sets (id, name, series_id, series_name, release_date, official_count,
                             total_count, logo, symbol, data, synced_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(id) DO UPDATE SET
             name=excluded.name, series_id=excluded.series_id, series_name=excluded.series_name,
             release_date=excluded.release_date, official_count=excluded.official_count,
             total_count=excluded.total_count, logo=excluded.logo, symbol=excluded.symbol,
             data=excluded.data, synced_at=excluded.synced_at""",
        (
            s["id"], s["name"], serie.get("id"), serie.get("name"), s.get("releaseDate"),
            counts.get("official"), counts.get("total"), s.get("logo"), s.get("symbol"),
            json.dumps(slim, ensure_ascii=False), now_iso(),
        ),
    )


def upsert_card(conn: sqlite3.Connection, card: dict, fetched_at: str | None = None) -> None:
    fetched_at = fetched_at or now_iso()
    pricing = card.get("pricing")
    data = {k: v for k, v in card.items() if k != "pricing"}
    hp = card.get("hp")
    conn.execute(
        """INSERT INTO cards (id, set_id, local_id, name, category, rarity, illustrator, hp,
                              image_base, data, pricing, fetched_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(id) DO UPDATE SET
             set_id=excluded.set_id, local_id=excluded.local_id, name=excluded.name,
             category=excluded.category, rarity=excluded.rarity, illustrator=excluded.illustrator,
             hp=excluded.hp, image_base=excluded.image_base, data=excluded.data,
             pricing=excluded.pricing, fetched_at=excluded.fetched_at""",
        (
            card["id"], (card.get("set") or {}).get("id") or card["id"].rsplit("-", 1)[0],
            card.get("localId", ""), card["name"], card.get("category"), card.get("rarity"),
            card.get("illustrator"), hp if isinstance(hp, int) else None, card.get("image"),
            json.dumps(data, ensure_ascii=False),
            json.dumps(pricing, ensure_ascii=False) if pricing is not None else None,
            fetched_at,
        ),
    )
    record_price_snapshot(conn, card["id"], pricing, day=fetched_at[:10])


def record_price_snapshot(conn: sqlite3.Connection, card_id: str, pricing: dict | None, day: str) -> None:
    for variant, p in tcgplayer_variants(pricing).items():
        conn.execute(
            """INSERT OR REPLACE INTO price_snapshots (card_id, day, variant, market, low, mid, high)
               VALUES (?,?,?,?,?,?,?)""",
            (card_id, day, variant, p.get("marketPrice"), p.get("lowPrice"), p.get("midPrice"), p.get("highPrice")),
        )


def fetched_card_ids(conn: sqlite3.Connection, set_id: str) -> set[str]:
    return {r[0] for r in conn.execute("SELECT id FROM cards WHERE set_id = ?", (set_id,))}


def get_card(conn: sqlite3.Connection, card_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM cards WHERE id = ?", (card_id,)).fetchone()
    if not row:
        return None
    card = json.loads(row["data"])
    card["pricing"] = json.loads(row["pricing"]) if row["pricing"] else None
    return {"card": card, "fetched_at": row["fetched_at"]}


def get_set(conn: sqlite3.Connection, set_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM sets WHERE id = ?", (set_id,)).fetchone()
    return dict(row) | {"data": json.loads(row["data"])} if row else None


def list_sets(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """SELECT s.id, s.name, s.series_id, s.series_name, s.release_date, s.official_count,
                  s.total_count, s.logo, s.symbol, COUNT(c.id) AS cached_cards
           FROM sets s LEFT JOIN cards c ON c.set_id = s.id
           GROUP BY s.id ORDER BY s.release_date DESC, s.id DESC"""
    ).fetchall()
    return [dict(r) for r in rows]


def search_cards(conn: sqlite3.Connection, q: str, limit: int = 25) -> list[dict]:
    """Cards by name, or by the number printed on the card ("078", "78", "078/103"),
    or both ("eevee 078"). Newest sets first."""
    words = q.strip().split()
    name_words, number, total = [], None, None
    for w in words:
        m = re.fullmatch(r"#?(\d{1,3})(?:/(\d{1,3}))?", w)
        if m and number is None:
            number, total = int(m.group(1)), int(m.group(2)) if m.group(2) else None
        else:
            name_words.append(w)
    where, args = [], []
    for w in name_words:
        where.append("c.name LIKE ? COLLATE NOCASE")
        args.append(f"%{w}%")
    if number is not None:
        # local ids are zero padded ("078"); some have prefixes (e.g. "TG05"), which match by name
        where.append("CAST(c.local_id AS INTEGER) = ? AND c.local_id GLOB '[0-9]*'")
        args.append(number)
    if total is not None:
        where.append("s.official_count = ?")
        args.append(total)
    if not where:
        return []
    rows = conn.execute(
        f"""SELECT c.id, c.name, c.local_id, c.rarity, c.set_id, s.name AS set_name, s.official_count
           FROM cards c JOIN sets s ON s.id = c.set_id
           WHERE {" AND ".join(where)}
           ORDER BY s.release_date DESC, c.local_id LIMIT ?""",
        (*args, limit),
    ).fetchall()
    return [dict(r) | {"image_url": f"/api/cards/{r['id']}/image"} for r in rows]


def price_history(conn: sqlite3.Connection, card_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT day, variant, market, low, mid, high FROM price_snapshots WHERE card_id = ? ORDER BY day",
        (card_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def counts(conn: sqlite3.Connection) -> dict:
    one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "sets": one("SELECT COUNT(*) FROM sets"),
        "cards": one("SELECT COUNT(*) FROM cards"),
        "priced_cards": one("SELECT COUNT(*) FROM cards WHERE json_extract(pricing, '$.tcgplayer') IS NOT NULL"),
    }


IMAGE_EXTS = (".webp", ".png")


def image_path(card_id: str, set_id: str, ext: str = ".webp") -> Path:
    return config.IMAGES_DIR / set_id / f"{card_id}{ext}"


def find_image(card_id: str, set_id: str) -> Path | None:
    """The cached image for a card, whichever format it was downloaded in."""
    for ext in IMAGE_EXTS:
        p = image_path(card_id, set_id, ext)
        if p.exists():
            return p
    return None
