"""MobileSAM detector. Skipped unless PyTorch, a GPU and the downloaded weights are present."""

import numpy as np
import pytest

from scanner.vision import sam_detect
from scanner.vision.detect import Target
from synth import facecam_scene, make_background
from test_detect import corner_error

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sam_detect.model_path().exists()),
    reason="needs CUDA and data/models/mobile_sam.pt (downloaded on first scan)",
)


@pytest.fixture(scope="module")
def sam():
    return sam_detect.shared()


def test_sam_finds_held_cards_in_facecam_scenes(sam):
    """The scenes the classic detector fails on (see xfail in test_detect).
    They're harsher than reality (the shirt matches the card border exactly), so
    this is a quality bar rather than per-scene precision."""
    errs = []
    for seed in range(10):
        img, quad = facecam_scene(seed)
        det = sam.detect(img, Target())
        errs.append(None if det is None else corner_error(det.corners, quad))
    found = [e for e in errs if e is not None]
    assert len(found) >= 8, errs
    assert sum(e < 0.05 for e in found) >= 7, errs


def test_sam_ignores_empty_box(sam):
    img = make_background(np.random.default_rng(5), "cloth")
    assert sam.detect(img, Target()) is None


def test_sam_finds_cards_without_a_target_box(sam):
    """Whole-frame search: a grid of prompts, no box."""
    errs = []
    for seed in range(10):
        img, quad = facecam_scene(seed)
        det = sam.detect(img)
        errs.append(None if det is None else corner_error(det.corners, quad))
    found = [e for e in errs if e is not None]
    assert len(found) >= 8, errs
    assert sum(e < 0.05 for e in found) >= 7, errs


def test_sam_follows_a_moving_card(sam):
    img, quad = facecam_scene(3)
    first = sam.detect(img)
    assert first is not None
    shifted = np.roll(img, 40, axis=1)  # the card moved 40 px right
    det = sam.detect(shifted, track=first.corners)
    assert det is not None and det.mode == "track"
    assert corner_error(det.corners, quad + [40, 0]) < 0.05


def test_sam_search_ignores_an_empty_frame(sam):
    img = make_background(np.random.default_rng(5), "cloth")
    assert sam.detect(img) is None
