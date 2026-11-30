"""Fine-tune the card embedder on the cached TCGdex scans.

    uv run python -m scanner.ident.train [--epochs 20] [--backbone NAME]

Every card scan is its own example; each training step damages a batch of
scans the way the webcam does (augment.py) and teaches the model to map the
damaged copy back to its clean scan (contrastive loss, the rest of the batch as negatives). The
result is saved to data/models/card_embedder.pt; build the index afterwards
with `python -m scanner.ident.index`.

Evaluation: a fixed set of damaged scans (different random seed from training)
plus any real flattened captures listed in data/ident/real_labels.json
({"capture file name": "card id"}).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config
from .augment import degrade
from .model import DEFAULT_BACKBONE, CardEmbedder, resize_batch
from .refs import art_groups, cache_dir, load_refs

CHECKPOINT = "card_embedder.pt"


def contrastive(q, k, groups, temp: float):
    """InfoNCE both ways: damaged copy q[i] must pick its clean scan k[i] out of the
    batch. Other scans with the same art are not counted as negatives."""
    logits = q @ k.T / temp
    same = (groups[:, None] == groups[None, :]) & ~torch.eye(len(q), dtype=torch.bool, device=q.device)
    logits = logits.masked_fill(same, float("-inf"))
    target = torch.arange(len(q), device=q.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


@torch.no_grad()
def embed_clean(model, refs_gpu: torch.Tensor, bs: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(refs_gpu), bs):
        x = refs_gpu[i:i + bs].permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(resize_batch(x)).float())
    return torch.cat(out)


@torch.no_grad()
def embed_float(model, x: torch.Tensor, bs: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(resize_batch(x[i:i + bs].cuda().float())).float())
    return torch.cat(out)


def load_real(ids: list[str]):
    """Real flattened captures with known labels, as float RGB tensors."""
    p = cache_dir() / "real_labels.json"
    if not p.exists():
        return [], None
    labels = json.loads(p.read_text())
    names, imgs, truth = [], [], []
    for name, cid in labels.items():
        f = config.DATA_DIR / "captures" / name
        if f.exists() and cid in ids:
            im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            imgs.append(cv2.resize(im, (252, 352), interpolation=cv2.INTER_AREA))
            names.append(name)
            truth.append(ids.index(cid))
    if not imgs:
        return [], None
    x = torch.from_numpy(np.stack(imgs)).cuda().permute(0, 3, 1, 2).float() / 255
    return list(zip(names, truth)), x


def evaluate(model, refs_gpu, groups_t, val_idx, val_x, real, real_x):
    model.eval()
    R = embed_clean(model, refs_gpu)
    Q = embed_float(model, val_x)
    top = (Q @ R.T).topk(5, dim=1).indices
    truth = torch.as_tensor(val_idx, device="cuda")
    art1 = (groups_t[top[:, 0]] == groups_t[truth]).float().mean().item()
    art5 = (groups_t[top] == groups_t[truth][:, None]).any(1).float().mean().item()
    res = {"art_top1": art1, "art_top5": art5}
    if real:
        rq = embed_float(model, real_x) @ R.T
        rtop = rq.argmax(1)
        res["real_art_top1"] = float(np.mean([groups_t[rtop[k]].item() == groups_t[t].item() for k, (_, t) in enumerate(real)]))
    model.train()
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone learning rate (head gets 20x)")
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=CHECKPOINT)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    ids, refs = load_refs()
    groups = art_groups(refs)
    print(f"{len(ids)} scans, {groups.max() + 1} art groups")
    refs_gpu = torch.from_numpy(refs).cuda()
    groups_t = torch.from_numpy(groups).cuda()

    gv = torch.Generator(device="cuda").manual_seed(12345)
    rng = np.random.default_rng(12345)
    val_idx = rng.choice(len(ids), min(args.val, len(ids)), replace=False)
    # kept on the CPU in half precision: GPU memory is needed for training
    val_x = torch.cat([degrade(refs_gpu[val_idx[i:i + 256]], gv).half().cpu() for i in range(0, len(val_idx), 256)])
    real, real_x = load_real(ids)

    model = CardEmbedder(args.backbone).cuda()
    model.backbone.set_grad_checkpointing(True)  # fits batch 128 x 2 views in 12 GB
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * 20},
    ], weight_decay=0.05)
    steps_per_epoch = len(ids) // args.batch
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch
    base = [g["lr"] for g in opt.param_groups]

    print("before training:", evaluate(model, refs_gpu, groups_t, val_idx, val_x, real, real_x))
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(len(ids), device="cuda")
        running = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            with torch.no_grad():
                strength = float(torch.rand(1, generator=g, device="cuda")) * 0.7 + 0.3
                x = resize_batch(degrade(refs_gpu[idx], g, strength))
                clean = resize_batch(refs_gpu[idx].permute(0, 3, 1, 2).float() / 255)
            f = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / total))
            for pg, lr in zip(opt.param_groups, base):
                pg["lr"] = lr * f
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb = model(torch.cat([x, clean]))
            emb = emb.float()
            loss = contrastive(emb[:len(idx)], emb[len(idx):], groups_t[idx], args.temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item()
            step += 1
            if step % 25 == 0:
                print(f"  step {step}/{total} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        msg = f"epoch {epoch + 1}/{args.epochs} loss {running / steps_per_epoch:.3f} ({time.time() - t0:.0f}s)"
        if (epoch + 1) % 4 == 0 or epoch + 1 == args.epochs:
            msg += f" {evaluate(model, refs_gpu, groups_t, val_idx, val_x, real, real_x)}"
        print(msg, flush=True)

    out = config.MODELS_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": args.backbone, "state_dict": model.state_dict()}, out)
    print("saved", out)


if __name__ == "__main__":
    main()
