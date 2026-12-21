"""Opened packs and the cards pulled from them (session history), plus the labels
that go with each scan's saved frames.

Every lock saves its frames under data/scans/<scan_id>/ (see vision/session.py).
When a pull is created or edited, label.json in that folder records the final
card and variant, so pack openings build a labelled set (for the identifier and,
later, the foil classifier). A pull whose card was replaced by the user is also
copied to data/captures/ and added to data/ident/real_labels.json, which training
uses as its real-world check.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3

from . import config, db

SCAN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9]{3,}$")


def _pull(row: sqlite3.Row) -> dict:
    return dict(row)


def new_pack(conn: sqlite3.Connection) -> dict:
    cur = conn.execute("INSERT INTO packs (started_at) VALUES (?)", (db.now_iso(),))
    conn.commit()
    return get_pack(conn, cur.lastrowid)


def get_pack(conn: sqlite3.Connection, pack_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM packs WHERE id = ?", (pack_id,)).fetchone()
    if not row:
        return None
    pulls = conn.execute("SELECT * FROM pulls WHERE pack_id = ? ORDER BY slot, id", (pack_id,)).fetchall()
    return dict(row) | {"pulls": [_pull(p) for p in pulls]}


def latest_pack(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute("SELECT id FROM packs ORDER BY id DESC LIMIT 1").fetchone()
    return get_pack(conn, row["id"]) if row else None


def list_packs(conn: sqlite3.Connection, limit: int = 50) -> list[dict]:
    rows = conn.execute(
        """SELECT p.*, COUNT(u.id) AS cards FROM packs p LEFT JOIN pulls u ON u.pack_id = p.id
           GROUP BY p.id ORDER BY p.id DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def finish_pack(conn: sqlite3.Connection, pack_id: int, total_usd: float | None) -> dict | None:
    conn.execute("UPDATE packs SET finished_at = ?, total_usd = ? WHERE id = ?", (db.now_iso(), total_usd, pack_id))
    conn.commit()
    return get_pack(conn, pack_id)


def add_pull(conn: sqlite3.Connection, pack_id: int, card_id: str, variant: str | None,
             confidence: float | None = None, scan_id: str | None = None) -> dict:
    slot = conn.execute("SELECT COALESCE(MAX(slot), -1) + 1 FROM pulls WHERE pack_id = ?", (pack_id,)).fetchone()[0]
    cur = conn.execute(
        """INSERT INTO pulls (pack_id, slot, card_id, matched_card_id, variant, confidence, scan_id, created_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (pack_id, slot, card_id, card_id, variant, confidence, _scan_id(scan_id), db.now_iso()),
    )
    conn.commit()
    pull = get_pull(conn, cur.lastrowid)
    write_label(pull)
    return pull


def get_pull(conn: sqlite3.Connection, pull_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM pulls WHERE id = ?", (pull_id,)).fetchone()
    return _pull(row) if row else None


def update_pull(conn: sqlite3.Connection, pull_id: int, *, card_id: str | None = None,
                variant: str | None = None, variant_set: bool = False, by_user: bool = True) -> dict | None:
    pull = get_pull(conn, pull_id)
    if not pull:
        return None
    if card_id is not None and card_id != pull["card_id"]:
        conn.execute("UPDATE pulls SET card_id = ?, corrected = ? WHERE id = ?",
                     (card_id, int(card_id != pull["matched_card_id"]), pull_id))
    if variant_set:
        conn.execute("UPDATE pulls SET variant = ?, variant_set_by_user = ? WHERE id = ?", (variant, int(by_user), pull_id))
    conn.commit()
    pull = get_pull(conn, pull_id)
    write_label(pull)
    return pull


def delete_pull(conn: sqlite3.Connection, pull_id: int) -> bool:
    pull = get_pull(conn, pull_id)
    if not pull:
        return False
    conn.execute("DELETE FROM pulls WHERE id = ?", (pull_id,))
    # keep slots contiguous
    conn.execute("UPDATE pulls SET slot = slot - 1 WHERE pack_id = ? AND slot > ?", (pull["pack_id"], pull["slot"]))
    conn.commit()
    scan = _scan_dir(pull["scan_id"])
    if scan and (scan / "label.json").exists():
        (scan / "label.json").unlink()
    _set_real_label(pull["scan_id"], None)
    return True


# ------------------------------------------------------------------ labels

def _scan_id(scan_id: str | None) -> str | None:
    return scan_id if scan_id and SCAN_ID.match(scan_id) else None


def _scan_dir(scan_id: str | None, create: bool = False):
    if not _scan_id(scan_id):
        return None
    d = config.DATA_DIR / "scans" / scan_id
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d if d.is_dir() else None


def write_label(pull: dict) -> None:
    """label.json next to the scan's frames, and a labelled capture for corrections."""
    scan = _scan_dir(pull.get("scan_id"), create=True)
    if not scan:
        return
    label = {
        "card_id": pull["card_id"],
        "matched_card_id": pull["matched_card_id"],
        "corrected": bool(pull["corrected"]),
        "variant": pull["variant"],
        "variant_set_by_user": bool(pull["variant_set_by_user"]),
        "confidence": pull["confidence"],
        "pack_id": pull["pack_id"],
        "slot": pull["slot"],
    }
    (scan / "label.json").write_text(json.dumps(label, indent=1))
    _set_real_label(pull["scan_id"], pull["card_id"] if pull["corrected"] else None)


def _set_real_label(scan_id: str | None, card_id: str | None) -> None:
    """Corrected scans join the real-capture set used to check training."""
    scan = _scan_dir(scan_id)
    if not scan or not (scan / "lock.jpg").exists():
        return
    name = f"scan-{scan_id}.jpg"
    labels_path = config.DATA_DIR / "ident" / "real_labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    if card_id:
        caps = config.DATA_DIR / "captures"
        caps.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(scan / "lock.jpg", caps / name)
        labels[name] = card_id
    elif name in labels:
        del labels[name]
        (config.DATA_DIR / "captures" / name).unlink(missing_ok=True)
    else:
        return
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(json.dumps(labels, indent=1))
