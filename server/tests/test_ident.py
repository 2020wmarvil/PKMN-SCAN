import numpy as np
import pytest

from scanner.ident.refs import art_groups

torch = pytest.importorskip("torch")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _cards(n, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (n, 12, 9, 3), dtype=np.uint8)
    import cv2

    return np.stack([cv2.resize(b, (252, 352), interpolation=cv2.INTER_CUBIC) for b in base])


def test_art_groups_merge_identical_art_only():
    imgs = _cards(5)
    reprint = imgs[2].copy()
    reprint[-14:-6, 12:90] = 0  # different set code and number, same art
    labels = art_groups(np.concatenate([imgs, reprint[None]]))
    assert labels[5] == labels[2]
    assert len(set(labels[:5])) == 5


def test_homography_identity_and_translation():
    from scanner.ident.augment import homography

    pts = torch.tensor([[[-1.0, -1], [1, -1], [1, 1], [-1, 1]]])
    assert torch.allclose(homography(pts, pts)[0], torch.eye(3), atol=1e-5)
    h = homography(pts + 0.5, pts)[0]
    assert torch.allclose(h @ torch.tensor([0.0, 0, 1]), torch.tensor([0.5, 0.5, 1]), atol=1e-5)


@cuda
def test_degrade_shapes_and_range():
    from scanner.ident.augment import degrade

    x = torch.from_numpy(_cards(4)).cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    out = degrade(x, g)
    assert out.shape == (4, 3, 352, 252)
    assert out.min() >= 0 and out.max() <= 1
    # damaged, but still the same picture
    clean = x.permute(0, 3, 1, 2).float() / 255
    assert not torch.allclose(out, clean)
    corr = [np.corrcoef(out[i].mean(0).cpu().numpy().ravel(), clean[i].mean(0).cpu().numpy().ravel())[0, 1] for i in range(4)]
    assert min(corr) > 0.3
