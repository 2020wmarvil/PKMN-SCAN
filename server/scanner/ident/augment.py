"""Webcam-style damage for clean card scans, run on the GPU in batches.

The embedding model is trained on TCGdex scans (perfect lighting, perfectly
flat) but has to recognise flattened webcam captures. Real captures from the
C920 face cam are washed out (raised blacks, low contrast), colour-cast, blurry
(autofocus sits on the face), carry glare and foil sparkle, have fingers over
the edges, and the warp is a few percent off so the rounded corners show
background. Each of those is simulated here with random strength per image.

Input: uint8 tensor (B, H, W, 3) RGB. Output: float tensor (B, 3, H, W) in [0, 1].
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _u(b, lo, hi, g):
    return torch.rand(b, generator=g, device=g.device) * (hi - lo) + lo


def homography(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """3x3 matrices mapping dst points to src points. src, dst: (B, 4, 2)."""
    b = src.shape[0]
    rows = []
    for i in range(4):
        x, y = dst[:, i, 0], dst[:, i, 1]
        u, v = src[:, i, 0], src[:, i, 1]
        z, o = torch.zeros_like(x), torch.ones_like(x)
        rows.append(torch.stack([x, y, o, z, z, z, -u * x, -u * y], 1))
        rows.append(torch.stack([z, z, z, x, y, o, -v * x, -v * y], 1))
    a = torch.stack(rows, 1)
    rhs = torch.stack([src[:, 0, 0], src[:, 0, 1], src[:, 1, 0], src[:, 1, 1],
                       src[:, 2, 0], src[:, 2, 1], src[:, 3, 0], src[:, 3, 1]], 1)
    h = torch.linalg.solve(a, rhs)
    return torch.cat([h, torch.ones(b, 1, device=h.device, dtype=h.dtype)], 1).view(b, 3, 3)


def _misalign(x, g, jitter):
    """Warp as if the detected corners were off by up to `jitter` of the size."""
    b, _, h, w = x.shape
    corners = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]], device=x.device, dtype=torch.float32)
    dst = corners.expand(b, 4, 2)
    src = dst + (torch.rand(b, 4, 2, generator=g, device=x.device) * 2 - 1) * 2 * jitter
    hm = homography(src, dst)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij")
    pts = torch.stack([xs, ys, torch.ones_like(xs)], -1).view(1, -1, 3).expand(b, -1, 3)
    m = pts @ hm.transpose(1, 2)
    grid = (m[..., :2] / m[..., 2:]).view(b, h, w, 2)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    inside = F.grid_sample(torch.ones_like(x[:, :1]), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    bg = torch.rand(b, 3, 1, 1, generator=g, device=x.device)  # hoodie, skin, desk...
    return out + (1 - inside) * bg


def _round_corners(x, g):
    """Background showing through the card's rounded corners."""
    b, _, h, w = x.shape
    r = 0.045 * w
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
    dx = torch.minimum(xs, w - 1 - xs).float()
    dy = torch.minimum(ys, h - 1 - ys).float()
    corner = (dx < r) & (dy < r) & ((r - dx) ** 2 + (r - dy) ** 2 > r * r)
    bg = torch.rand(b, 3, 1, 1, generator=g, device=x.device)
    return torch.where(corner, bg, x)


def _blur(x, g, max_sigma):
    """Per-image anisotropic Gaussian (defocus plus motion along a random angle)."""
    b, c, h, w = x.shape
    k = 15
    s1 = _u(b, 0.2, max_sigma, g)
    s2 = s1 * _u(b, 0.3, 1.0, g)
    ang = _u(b, 0, math.pi, g)
    r = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    ca, sa = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    u = xx * ca + yy * sa
    v = -xx * sa + yy * ca
    ker = torch.exp(-(u ** 2) / (2 * s1[:, None, None] ** 2) - (v ** 2) / (2 * s2[:, None, None] ** 2))
    ker = ker / ker.sum((1, 2), keepdim=True)
    ker = ker.repeat_interleave(c, 0)[:, None]
    out = F.conv2d(F.pad(x.reshape(1, b * c, h, w), (k // 2,) * 4, mode="replicate"), ker, groups=b * c)
    return out.view(b, c, h, w)


def _lowres(x, g, min_scale):
    """Lose detail the way a small card in a 1080p frame does."""
    b, c, h, w = x.shape
    s = float(_u(1, min_scale, 1.0, g))
    small = F.interpolate(x, size=(max(8, int(h * s)), max(8, int(w * s))), mode="area")
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def _blobs(b, h, w, g, n, rmin, rmax):
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h, device=g.device), torch.linspace(0, w / h, w, device=g.device), indexing="ij")
    out = torch.zeros(b, 1, h, w, device=g.device)
    for _ in range(n):
        cx, cy = _u(b, 0, w / h, g), _u(b, 0, 1, g)
        r = _u(b, rmin, rmax, g)
        d2 = (xs[None] - cx[:, None, None]) ** 2 + (ys[None] - cy[:, None, None]) ** 2
        out += torch.exp(-d2 / (2 * r[:, None, None] ** 2))[:, None]
    return out


def _glare(x, g, p):
    b, _, h, w = x.shape
    on = (torch.rand(b, generator=g, device=x.device) < p).float()[:, None, None, None]
    amp = _u(b, 0.1, 0.8, g)[:, None, None, None]
    tint = 0.8 + 0.2 * torch.rand(b, 3, 1, 1, generator=g, device=x.device)
    return x + on * amp * tint * _blobs(b, h, w, g, 2, 0.04, 0.35)


def _foil(x, g, p):
    """Rainbow sheen: smooth hue bands over part of the card."""
    b, _, h, w = x.shape
    on = (torch.rand(b, generator=g, device=x.device) < p).float()[:, None, None, None]
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h, device=x.device), torch.linspace(0, 1, w, device=x.device), indexing="ij")
    ang = _u(b, 0, math.pi, g)[:, None, None]
    freq = _u(b, 2, 10, g)[:, None, None]
    ph = _u(b, 0, 2 * math.pi, g)[:, None, None]
    t = (xs * torch.cos(ang) + ys * torch.sin(ang)) * freq * 2 * math.pi + ph
    rainbow = torch.stack([torch.sin(t), torch.sin(t + 2.1), torch.sin(t + 4.2)], 1) * 0.5 + 0.5
    mask = _blobs(b, h, w, g, 1, 0.2, 0.6).clamp(0, 1)
    amp = _u(b, 0.05, 0.3, g)[:, None, None, None]
    return x + on * amp * mask * (rainbow - 0.3)


def _fingers(x, g, p):
    """A thumb or fingertip over an edge."""
    b, _, h, w = x.shape
    on = torch.rand(b, generator=g, device=x.device) < p
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h, device=x.device), torch.linspace(0, 1, w, device=x.device), indexing="ij")
    side = torch.randint(0, 4, (b,), generator=g, device=x.device)
    along = _u(b, 0.1, 0.9, g)
    cx = torch.where(side == 0, torch.zeros_like(along), torch.where(side == 1, torch.ones_like(along), along))
    cy = torch.where(side == 2, torch.zeros_like(along), torch.where(side == 3, torch.ones_like(along), along))
    rx, ry = _u(b, 0.05, 0.14, g), _u(b, 0.04, 0.1, g)
    d = ((xs[None] - cx[:, None, None]) / rx[:, None, None]) ** 2 + ((ys[None] - cy[:, None, None]) / ry[:, None, None]) ** 2
    m = ((d < 1) & on[:, None, None])[:, None]
    skin = torch.stack([_u(b, 0.55, 0.95, g), _u(b, 0.4, 0.75, g), _u(b, 0.3, 0.6, g)], 1)[:, :, None, None]
    return torch.where(m, skin, x)


def _colour(x, g):
    b = x.shape[0]
    shape = (b, 1, 1, 1)
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * _u(b, 0.35, 1.2, g).view(shape)  # saturation
    x = x.clamp(1e-4, 1) ** _u(b, 0.6, 1.5, g).view(shape)  # exposure curve
    lo = _u(b, 0.0, 0.4, g).view(shape)  # washed out: raised blacks
    x = lo + x * (1 - lo) * _u(b, 0.75, 1.15, g).view(shape)
    x = x * (0.8 + 0.4 * torch.rand(b, 3, 1, 1, generator=g, device=x.device))  # white balance
    return x


def degrade(imgs: torch.Tensor, g: torch.Generator, strength: float = 1.0) -> torch.Tensor:
    """uint8 (B, H, W, 3) RGB -> float (B, 3, H, W) in [0, 1] with webcam damage."""
    x = imgs.permute(0, 3, 1, 2).float() / 255
    b = x.shape[0]
    x = _misalign(x, g, 0.035 * strength)
    x = _round_corners(x, g)
    x = _foil(x, g, 0.3 * strength)
    x = _glare(x, g, 0.6 * strength)
    x = _fingers(x, g, 0.4 * strength)
    x = _colour(x, g)
    x = _blur(x, g, 0.5 + 2.5 * strength)
    x = _lowres(x, g, 1 - 0.6 * strength)
    x = x + torch.randn(x.shape, generator=g, device=x.device) * _u(b, 0, 0.04 * strength, g).view(b, 1, 1, 1)
    return x.clamp(0, 1)
