"""Pull modern English sets, cards, prices and images from TCGdex into the local cache.

Resumable: cards and images already cached are skipped unless --refresh is given,
so a run interrupted by TCGdex outages can simply be started again.

    uv run python -m scanner.sync                 # all default series
    uv run python -m scanner.sync --sets me06     # one set
    uv run python -m scanner.sync --refresh       # re-fetch cards (fresh prices)
"""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
import time
from dataclasses import dataclass, field

from . import config, db
from .tcgdex import NotFound, TCGdex, TCGdexError


@dataclass
class SetResult:
    set_id: str
    name: str = ""
    cards_total: int = 0
    cards_fetched: int = 0
    cards_failed: list[str] = field(default_factory=list)
    images_downloaded: int = 0
    images_missing: int = 0  # card has no image on TCGdex
    images_failed: list[str] = field(default_factory=list)


async def _fetch_card(api: TCGdex, card_id: str) -> dict | Exception:
    try:
        return await api.card(card_id)
    except TCGdexError as e:
        return e


# Some cards list an image but have no high.webp (e.g. sv03.5-163), so fall back.
IMAGE_CANDIDATES = (("high.webp", ".webp"), ("high.png", ".png"), ("low.webp", ".webp"))


async def _download_image(api: TCGdex, card_id: str, set_id: str, image_base: str) -> Exception | None:
    """None on success, NotFound if TCGdex has no file at all, other errors on failure."""
    for name, ext in IMAGE_CANDIDATES:
        try:
            await api.download(f"{image_base}/{name}", db.image_path(card_id, set_id, ext))
            return None
        except NotFound as e:
            last = e
        except TCGdexError as e:
            return e
    return last


async def sync_set(api: TCGdex, conn: sqlite3.Connection, set_id: str, *, refresh: bool, images: bool) -> SetResult:
    res = SetResult(set_id)
    s = await api.set(set_id)
    res.name = s["name"]
    db.upsert_set(conn, s)
    conn.commit()

    brief = s.get("cards") or []
    res.cards_total = len(brief)
    have = db.fetched_card_ids(conn, set_id)
    todo = [c["id"] for c in brief if refresh or c["id"] not in have]

    results = await asyncio.gather(*(_fetch_card(api, cid) for cid in todo))
    for cid, card in zip(todo, results):
        if isinstance(card, Exception):
            res.cards_failed.append(cid)
        else:
            db.upsert_card(conn, card)
            res.cards_fetched += 1
    conn.commit()

    if images:
        jobs = []
        for row in conn.execute("SELECT id, image_base FROM cards WHERE set_id = ?", (set_id,)):
            if not row["image_base"]:
                res.images_missing += 1
            elif not db.find_image(row["id"], set_id):
                jobs.append((row["id"], row["image_base"]))
        errs = await asyncio.gather(*(_download_image(api, cid, set_id, base) for cid, base in jobs))
        for (cid, _), err in zip(jobs, errs):
            if isinstance(err, NotFound):
                res.images_missing += 1
            elif err:
                res.images_failed.append(cid)
            else:
                res.images_downloaded += 1
    return res


async def run(series_ids: list[str], only_sets: list[str] | None, *, refresh: bool, images: bool, concurrency: int) -> list[SetResult]:
    conn = db.connect()
    results: list[SetResult] = []
    started = time.monotonic()
    async with TCGdex(concurrency=concurrency) as api:
        set_ids: list[str] = []
        if only_sets:
            set_ids = list(only_sets)
        else:
            for sid in series_ids:
                serie = await api.series(sid)
                set_ids += [s["id"] for s in serie.get("sets", [])]
        print(f"Syncing {len(set_ids)} sets into {config.DB_PATH}")
        for i, set_id in enumerate(set_ids, 1):
            try:
                r = await sync_set(api, conn, set_id, refresh=refresh, images=images)
            except TCGdexError as e:
                print(f"[{i}/{len(set_ids)}] {set_id}: FAILED ({e})")
                results.append(SetResult(set_id, cards_failed=["<set>"]))
                continue
            results.append(r)
            line = f"[{i}/{len(set_ids)}] {set_id:<10} {r.name:<36} {r.cards_total:>4} cards, fetched {r.cards_fetched}"
            if images:
                line += f", images +{r.images_downloaded}"
                if r.images_missing:
                    line += f" ({r.images_missing} have no image)"
            if r.cards_failed or r.images_failed:
                line += f"  FAILED: {len(r.cards_failed)} cards, {len(r.images_failed)} images"
            print(line, flush=True)

    failed_cards = sum(len(r.cards_failed) for r in results)
    failed_images = sum(len(r.images_failed) for r in results)
    c = db.counts(conn)
    conn.close()
    print(f"\nDone in {time.monotonic() - started:.0f}s. Cache: {c['sets']} sets, {c['cards']} cards ({c['priced_cards']} with prices).")
    if failed_cards or failed_images:
        print(f"{failed_cards} cards and {failed_images} images failed. Run the same command again to retry them.")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", nargs="+", default=list(config.DEFAULT_SERIES), help="TCGdex series ids (default: sv me)")
    p.add_argument("--sets", nargs="+", help="Only these set ids (overrides --series)")
    p.add_argument("--refresh", action="store_true", help="Re-fetch cards that are already cached (updates prices)")
    p.add_argument("--no-images", action="store_true", help="Skip downloading card images")
    p.add_argument("--concurrency", type=int, default=6)
    a = p.parse_args(argv)
    results = asyncio.run(run(a.series, a.sets, refresh=a.refresh, images=not a.no_images, concurrency=a.concurrency))
    return 1 if any(r.cards_failed or r.images_failed for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
