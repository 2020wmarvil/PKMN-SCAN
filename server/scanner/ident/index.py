"""Embedding index of every cached card scan.

    uv run python -m scanner.ident.index

Embeds each clean TCGdex scan with the trained model and saves the vectors,
card ids and art groups to data/ident/index.npz. Rebuild after a sync adds
new cards (takes ~15 s on the GPU).
"""

from __future__ import annotations

import numpy as np
import torch

from .. import config
from .model import CardEmbedder, resize_batch
from .refs import art_groups, cache_dir, load_refs
from .train import CHECKPOINT

INDEX_FILE = "index.npz"


def index_path():
    return cache_dir() / INDEX_FILE


def load_model(device: str = "cuda") -> CardEmbedder:
    ckpt = torch.load(config.MODELS_DIR / CHECKPOINT, map_location=device, weights_only=True)
    model = CardEmbedder(ckpt["backbone"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def build(device: str = "cuda") -> dict:
    ids, refs = load_refs()
    groups = art_groups(refs)
    model = load_model(device)
    vecs = []
    for i in range(0, len(refs), 128):
        x = torch.from_numpy(refs[i:i + 128]).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            vecs.append(model(resize_batch(x)).float().cpu())
    vecs = torch.cat(vecs).numpy().astype(np.float32)
    np.savez(index_path(), vecs=vecs, ids=np.array(ids), groups=groups)
    return {"cards": len(ids), "art_groups": int(groups.max()) + 1}


if __name__ == "__main__":
    print(build())
