"""Card embedding model: a timm backbone plus a small projection to a unit vector.

Trained (see train.py) so that a flattened webcam capture lands next to the
clean TCGdex scan of the same art.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Card images are fed at the card's own proportions (patch-14 grid of 16 x 22).
INPUT_W, INPUT_H = 224, 308
EMBED_DIM = 256
DEFAULT_BACKBONE = "vit_small_patch14_dinov2.lvd142m"


class CardEmbedder(nn.Module):
    def __init__(self, backbone: str = DEFAULT_BACKBONE, pretrained: bool = True, dim: int = EMBED_DIM) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))
        self.head = nn.Linear(self.backbone.num_features * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: float (B, 3, H, W) RGB in [0, 1], already INPUT_H x INPUT_W. Returns unit vectors."""
        f = self.backbone.forward_features((x - self.mean) / self.std)
        n = getattr(self.backbone, "num_prefix_tokens", 1)
        feats = torch.cat([f[:, 0], f[:, n:].mean(1)], 1)  # CLS token + mean of patch tokens
        return F.normalize(self.head(feats), dim=-1)


def resize_batch(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2:] != (INPUT_H, INPUT_W):
        x = F.interpolate(x, size=(INPUT_H, INPUT_W), mode="bilinear", antialias=True, align_corners=False)
    return x
