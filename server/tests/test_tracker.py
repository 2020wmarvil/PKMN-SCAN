import cv2
import numpy as np

from scanner.vision.detect import detect_card
from scanner.vision.tracker import CardTracker, State, TrackerConfig
from synth import compose, make_background, make_card, random_card_quad

CFG = TrackerConfig(steady_frames=4, lost_frames=3, min_sharpness=10)


def frames_of(card, bg, quad, n, jitter=0.0, rng=None, blur=1.0):
    rng = rng or np.random.default_rng(0)
    for _ in range(n):
        q = quad + (rng.normal(0, jitter, quad.shape) if jitter else 0)
        yield compose(card, bg, q.astype(np.float32), blur=blur)


def run(tracker, frames):
    return [tracker.update(f, detect_card(f)) for f in frames]


def setup(seed=0):
    rng = np.random.default_rng(seed)
    return rng, make_card(rng), make_card(rng), make_background(rng, "dark"), random_card_quad(rng)


def test_locks_once_when_card_is_held_steady():
    rng, card, _, bg, quad = setup()
    t = CardTracker(CFG)
    ups = run(t, frames_of(card, bg, quad, 10))
    locks = [u.lock for u in ups if u.lock]
    assert len(locks) == 1
    assert locks[0].warp.shape == (880, 630, 3)
    assert ups[0].state == State.TRACKING
    assert ups[-1].state == State.LOCKED


def test_no_lock_while_card_moves():
    rng, card, _, bg, quad = setup()
    t = CardTracker(CFG)
    moving = (compose(card, bg, (quad + [i * 15, 0]).astype(np.float32)) for i in range(10))
    ups = run(t, moving)
    assert not any(u.lock for u in ups)
    assert all(u.state == State.TRACKING for u in ups)


def test_no_lock_when_blurry():
    rng, card, _, bg, quad = setup()
    t = CardTracker(TrackerConfig(steady_frames=4, min_sharpness=10_000))
    ups = run(t, frames_of(card, bg, quad, 10))
    assert not any(u.lock for u in ups)
    assert ups[-1].sharpness is not None


def test_swapping_cards_locks_again_without_an_empty_frame():
    rng, card_a, card_b, bg, quad = setup()
    t = CardTracker(CFG)
    ups = run(t, frames_of(card_a, bg, quad, 8)) + run(t, frames_of(card_b, bg, quad, 8))
    locks = [u.lock for u in ups if u.lock]
    assert [l.seq for l in locks] == [1, 2]
    assert max(u.change for u in ups if u.change is not None) > CFG.change_threshold


def test_removing_and_showing_again_locks_again():
    rng, card, _, bg, quad = setup()
    t = CardTracker(CFG)
    empty = [bg] * 4
    ups = run(t, frames_of(card, bg, quad, 8)) + run(t, empty) + run(t, frames_of(card, bg, quad, 8))
    assert sum(1 for u in ups if u.lock) == 2
    assert any(u.state == State.SEARCHING for u in ups)


def test_brief_dropout_keeps_the_lock():
    rng, card, _, bg, quad = setup()
    t = CardTracker(CFG)
    ups = run(t, frames_of(card, bg, quad, 8)) + run(t, [bg]) + run(t, frames_of(card, bg, quad, 8))
    assert sum(1 for u in ups if u.lock) == 1  # one missed frame isn't a removal


def test_small_hand_shake_still_locks():
    rng, card, _, bg, quad = setup()
    t = CardTracker(CFG)
    ups = run(t, frames_of(card, bg, quad, 12, jitter=0.8, rng=rng))
    assert sum(1 for u in ups if u.lock) == 1


def test_same_card_under_different_lighting_is_not_a_new_card():
    rng, card, _, bg, quad = setup()
    t = CardTracker(CFG)
    dim = cv2.convertScaleAbs(card, alpha=0.75, beta=-10)
    ups = run(t, frames_of(card, bg, quad, 8)) + run(t, frames_of(dim, bg, quad, 8))
    assert sum(1 for u in ups if u.lock) == 1


def _drifting(card, bg, quad, n, step=4):
    # slow hand drift: too much movement for a steady lock, little enough for a quick one
    return [compose(card, bg, (quad + [i * step, 0]).astype(np.float32)) for i in range(n)]


def test_quick_lock_when_identifications_agree():
    rng, card, _, bg, quad = setup()
    calls = []

    def ident(warp):
        calls.append(1)
        return "card-a", 0.97, {"id": "card-a"}

    t = CardTracker(TrackerConfig(steady_frames=20, min_sharpness=10, steady_move=0.001), identify=ident)
    ups = run(t, _drifting(card, bg, quad, 6))
    locks = [u.lock for u in ups if u.lock]
    assert len(locks) == 1 and locks[0].quick and locks[0].match == {"id": "card-a"}
    # first frame has no previous position, so agreement needs frames 2 and 3
    assert ups.index(next(u for u in ups if u.lock)) == 2
    assert ups[-1].state == State.LOCKED


def test_no_quick_lock_when_identifications_disagree_or_are_unsure():
    rng, card, _, bg, quad = setup()
    answers = iter([("a", 0.97), ("b", 0.97), ("a", 0.97), ("b", 0.5), ("b", 0.5), ("a", 0.6)])

    def ident(warp):
        k, c = next(answers)
        return k, c, None

    t = CardTracker(TrackerConfig(steady_frames=20, min_sharpness=10, steady_move=0.001), identify=ident)
    ups = run(t, _drifting(card, bg, quad, 7))
    assert not any(u.lock for u in ups)
