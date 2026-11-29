import cv2
import numpy as np
from fastapi.testclient import TestClient

from scanner.api import app
from synth import compose, make_background, make_card, random_card_quad


def jpeg(img) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def test_streaming_frames_captures_the_card(tmp_data_dir):
    rng = np.random.default_rng(1)
    frame = jpeg(compose(make_card(rng), make_background(rng, "dark"), random_card_quad(rng)))
    with TestClient(app) as client, client.websocket_connect("/ws/scan") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "settings" and hello["tracker"]["steady_frames"] > 0

        ws.send_json({"debug": True, "save_captures": True, "target": None, "tracker": {"min_sharpness": 5, "steady_frames": 3}})
        s = ws.receive_json()
        assert s["debug"] is True and s["tracker"]["steady_frames"] == 3

        msgs = []
        for _ in range(6):
            ws.send_bytes(frame)
            msgs.append(ws.receive_json())

    assert msgs[0]["state"] == "tracking"
    assert msgs[0]["detection"]["refined"] is True
    assert msgs[0]["debug"]["edges"].startswith("data:image/jpeg;base64,")
    locks = [m["lock"] for m in msgs if m["lock"]]
    assert len(locks) == 1
    assert locks[0]["image"].startswith("data:image/jpeg;base64,")
    assert (tmp_data_dir / locks[0]["saved_as"]).exists()
    assert msgs[-1]["state"] == "locked"


def test_bad_frame_and_bad_settings_are_reported():
    with TestClient(app) as client, client.websocket_connect("/ws/scan") as ws:
        ws.receive_json()
        ws.send_bytes(b"not a jpeg")
        assert ws.receive_json()["type"] == "error"
        ws.send_text("{nope")
        assert ws.receive_json()["type"] == "error"


def test_debug_page_is_served():
    with TestClient(app) as client:
        r = client.get("/debug")
        assert r.status_code == 200 and "PKMN//SCAN" in r.text


def test_recording_saves_raw_frames(tmp_data_dir):
    rng = np.random.default_rng(2)
    frame = jpeg(make_background(rng, "dark"))
    with TestClient(app) as client, client.websocket_connect("/ws/scan") as ws:
        ws.receive_json()
        ws.send_json({"record": True, "detector": "classic", "target": {"cx": 0.4, "cy": 0.5, "height": 0.7}})
        s = ws.receive_json()
        assert s["recording"].startswith("frames/") and s["target"]["cx"] == 0.4
        for _ in range(9):
            ws.send_bytes(frame)
            m = ws.receive_json()
        assert m["recorded"] == 3 and m["target_box"] is not None
        ws.send_json({"record": False})
        assert ws.receive_json()["recording"] is None
    folder = tmp_data_dir / s["recording"]
    assert len(list(folder.glob("*.jpg"))) == 3
    assert (folder / "settings.json").exists()
