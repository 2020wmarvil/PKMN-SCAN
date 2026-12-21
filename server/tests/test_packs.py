import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scanner import db
from scanner.api import app
from scanner.vision import session as session_mod
from scanner.vision.session import ScanSession, card_info
from synth import compose, make_background, make_card, random_card_quad


@pytest.fixture
def seeded(cards, delta_reign):
    conn = db.connect()
    db.upsert_set(conn, delta_reign)
    for c in cards.values():
        db.upsert_card(conn, c)
    conn.commit()
    conn.close()


@pytest.fixture
def client(seeded):
    with TestClient(app) as c:
        yield c


def test_search_by_name_number_and_both(seeded):
    conn = db.connect()
    ids = lambda q: [r["id"] for r in db.search_cards(conn, q)]  # noqa: E731
    assert ids("eevee") == ["me06-078"]
    assert ids("078") == ["me06-078"]
    assert ids("78") == ["me06-078"]
    assert ids("078/103") == ["me06-078"]
    assert ids("078/200") == []
    assert ids("eevee 078") == ["me06-078"]
    assert ids("eevee 079") == []
    assert db.search_cards(conn, "eevee")[0]["image_url"] == "/api/cards/me06-078/image"
    conn.close()


def test_card_info_has_set_details_and_prices(seeded):
    info = card_info("me06-078")
    assert info["set_name"] == "Delta Reign" and info["set_total"] == 103 and info["series"] == "Mega Evolution"
    assert set(info["price"]["variants"]) == {"normal", "reverse-holofoil"}
    assert info["details"]["hp"] and info["details"]["attacks"]


def test_pack_lifecycle(client):
    assert client.get("/api/packs/latest").json() is None
    pack = client.post("/api/packs").json()
    assert pack["pulls"] == [] and pack["finished_at"] is None

    a = client.post(f"/api/packs/{pack['id']}/pulls", json={"card_id": "me06-078", "variant": "normal", "confidence": 0.97}).json()
    b = client.post(f"/api/packs/{pack['id']}/pulls", json={"card_id": "me06-055", "variant": None, "confidence": 0.6}).json()
    assert (a["slot"], b["slot"]) == (0, 1)

    # replace the second card; the variant is re-guessed, not set by the user
    b = client.patch(f"/api/pulls/{b['id']}", json={"card_id": "me06-138", "variant": "holofoil", "variant_by_user": False}).json()
    assert b["card_id"] == "me06-138" and b["matched_card_id"] == "me06-055" and b["corrected"] == 1
    assert b["variant"] == "holofoil" and b["variant_set_by_user"] == 0
    # user picks a variant on the first
    a = client.patch(f"/api/pulls/{a['id']}", json={"variant": "reverse-holofoil"}).json()
    assert a["variant"] == "reverse-holofoil" and a["variant_set_by_user"] == 1 and a["corrected"] == 0
    # changing back to the scanner's card clears "corrected"
    b = client.patch(f"/api/pulls/{b['id']}", json={"card_id": "me06-055"}).json()
    assert b["corrected"] == 0

    assert client.delete(f"/api/pulls/{a['id']}").json() == {"ok": True}
    latest = client.get("/api/packs/latest").json()
    assert [p["slot"] for p in latest["pulls"]] == [0]  # slots stay contiguous

    done = client.post(f"/api/packs/{pack['id']}/finish", json={"total_usd": 1.5}).json()
    assert done["finished_at"] and done["total_usd"] == 1.5
    assert client.get("/api/packs").json()[0]["cards"] == 1
    assert client.post("/api/packs/999/pulls", json={"card_id": "x"}).status_code == 404
    assert client.patch("/api/pulls/999", json={"variant": "normal"}).status_code == 404


def test_card_info_endpoint(client):
    assert client.get("/api/cards/me06-078/info").json()["name"] == "Eevee"
    assert client.get("/api/cards/nope-001/info").status_code == 404


def test_corrections_become_labelled_captures(client, tmp_data_dir):
    scan_id = "20261129-120000-123"
    scan = tmp_data_dir / "scans" / scan_id
    scan.mkdir(parents=True)
    cv2.imwrite(str(scan / "lock.jpg"), np.zeros((880, 630, 3), np.uint8))
    pack = client.post("/api/packs").json()
    pull = client.post(f"/api/packs/{pack['id']}/pulls", json={"card_id": "me06-055", "scan_id": scan_id}).json()
    label = json.loads((scan / "label.json").read_text())
    assert label["card_id"] == "me06-055" and label["corrected"] is False
    real = tmp_data_dir / "ident" / "real_labels.json"
    assert not real.exists()

    client.patch(f"/api/pulls/{pull['id']}", json={"card_id": "me06-078"})
    assert json.loads((scan / "label.json").read_text())["card_id"] == "me06-078"
    assert json.loads(real.read_text()) == {f"scan-{scan_id}.jpg": "me06-078"}
    assert (tmp_data_dir / "captures" / f"scan-{scan_id}.jpg").exists()

    client.delete(f"/api/pulls/{pull['id']}")
    assert json.loads(real.read_text()) == {}
    assert not (scan / "label.json").exists()


def test_bad_scan_ids_are_ignored(client, tmp_data_dir):
    pack = client.post("/api/packs").json()
    pull = client.post(f"/api/packs/{pack['id']}/pulls", json={"card_id": "me06-055", "scan_id": "../../evil"}).json()
    assert pull["scan_id"] is None
    assert not (tmp_data_dir / "scans").exists()


def test_lock_saves_the_scan_frames(tmp_data_dir):
    rng = np.random.default_rng(1)
    frame = compose(make_card(rng), make_background(rng, "dark"), random_card_quad(rng))
    jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    s = ScanSession()
    s.detector, s.identify = "classic", False
    s.tracker.identify = None
    s.configure({"tracker": {"min_sharpness": 5, "steady_frames": 3}})
    msgs = [s.process(jpeg) for _ in range(12)]
    [lock] = [m["lock"] for m in msgs if m["lock"]]
    session_mod.wait_for_writes()
    files = sorted(p.name for p in (tmp_data_dir / "scans" / lock["scan_id"]).iterdir())
    assert files[-1] == "lock.jpg"
    assert len(files) - 1 == (12 - 3) // session_mod.SCAN_EVERY  # frames while it stayed locked
    assert cv2.imread(str(tmp_data_dir / "scans" / lock["scan_id"] / "01.jpg")).shape == (352, 252, 3)

    # the UI skipped it: frames are deleted and no more are written
    s.configure({"discard_scan": lock["scan_id"]})
    s.process(jpeg)
    session_mod.wait_for_writes()
    assert not (tmp_data_dir / "scans" / lock["scan_id"]).exists()
    s.configure({"discard_scan": "../.."})  # ignored


def test_ui_page_without_a_build(client, monkeypatch, tmp_path):
    from scanner import api

    monkeypatch.setattr(api, "APP_DIR", tmp_path / "none")
    r = client.get("/")
    assert r.status_code == 200 and "npm run build" in r.text


def test_built_ui_assets_have_browser_mime_types(client, monkeypatch, tmp_path):
    from scanner import api

    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<p>PKMN//SCAN</p>")
    (tmp_path / "assets" / "app.js").write_text("export {}")
    monkeypatch.setattr(api, "APP_DIR", tmp_path)
    assert "PKMN//SCAN" in client.get("/").text
    for route in client.app.routes:
        if getattr(route, "name", "") == "assets":
            monkeypatch.setattr(route.app, "directory", str(tmp_path / "assets"))
            monkeypatch.setattr(route.app, "all_directories", [str(tmp_path / "assets")])
    r = client.get("/assets/app.js")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
