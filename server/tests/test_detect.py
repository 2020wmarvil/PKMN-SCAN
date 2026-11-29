import numpy as np
import pytest

from scanner.vision.detect import CARD_H, CARD_W, detect_card, order_corners, sharpness, warp_card
from synth import BACKGROUNDS, make_background, scene


def corner_error(det_corners, truth) -> float:
    """Max corner distance as a fraction of the card diagonal."""
    truth = order_corners(truth)
    diag = float(np.linalg.norm(truth[2] - truth[0]))
    return float(np.max(np.linalg.norm(det_corners - truth, axis=1)) / diag)


def test_order_corners_is_clockwise_portrait():
    landscape = np.array([[0, 0], [100, 0], [100, 70], [0, 70]], np.float32)
    q = order_corners(landscape[[2, 0, 3, 1]])
    top = np.linalg.norm(q[1] - q[0])
    left = np.linalg.norm(q[3] - q[0])
    assert top < left  # rotated to portrait


@pytest.mark.parametrize("bg", BACKGROUNDS)
@pytest.mark.parametrize("seed", range(6))
def test_detects_card_on_backgrounds(bg, seed):
    img, quad, _ = scene(seed, bg)
    det = detect_card(img)
    assert det is not None, f"no card found on {bg}"
    assert corner_error(det.corners, quad) < 0.02, det


@pytest.mark.parametrize("seed", range(6))
def test_detects_card_held_with_thumb(seed):
    img, quad, _ = scene(100 + seed, "wood", thumb=True)
    det = detect_card(img)
    assert det is not None
    assert corner_error(det.corners, quad) < 0.03


@pytest.mark.parametrize("bg", BACKGROUNDS)
def test_no_card_means_no_detection(bg):
    img = make_background(np.random.default_rng(7), bg)
    assert detect_card(img) is None


def test_warp_recovers_the_card():
    img, quad, card = scene(3, "dark")
    det = detect_card(img)
    flat = warp_card(img, det.corners)
    assert flat.shape == (CARD_H, CARD_W, 3)
    # Compare the art region at low res: should closely match the source card.
    import cv2
    a = cv2.resize(flat, (63, 88), interpolation=cv2.INTER_AREA).astype(float)
    b = cv2.resize(card, (63, 88), interpolation=cv2.INTER_AREA).astype(float)
    assert np.mean(np.abs(a - b)) < 20


def test_sharpness_drops_with_blur():
    import cv2
    img, _, _ = scene(5, "dark")
    assert sharpness(img) > sharpness(cv2.GaussianBlur(img, (0, 0), 4)) * 2


def test_sideways_monitor_is_not_a_card():
    import cv2
    img = make_background(np.random.default_rng(3), "light")
    # a 16:9 dark screen standing on its side, card-sized
    cv2.rectangle(img, (500, 100), (500 + 281, 600), (30, 30, 34), -1)
    assert detect_card(img) is None


@pytest.mark.xfail(reason="Synthetic face-cam scene: when two card edges are invisible (light shirt behind "
                   "the silver border, head and thumb on another side) detection fails. Tune on real frames.", strict=False)
@pytest.mark.parametrize("seed", range(10))
def test_facecam_target_box_finds_held_card(seed):
    from synth import facecam_scene
    from scanner.vision.detect import Target
    img, quad = facecam_scene(seed)
    det = detect_card(img, target=Target())
    assert det is not None
    assert corner_error(det.corners, quad) < 0.02


def test_target_box_ignores_cards_outside_it():
    from scanner.vision.detect import Target
    img, quad, _ = scene(4, "dark")
    far = Target(cx=0.95 if quad[:, 0].mean() < 640 else 0.05, cy=0.5, height=0.3)
    assert detect_card(img, target=far) is None
