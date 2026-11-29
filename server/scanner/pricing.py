"""Turn TCGdex `pricing` blobs into the numbers the UI shows.

Headline value is the TCGplayer market price (USD) for a variant.
The trend comes from Cardmarket's 30/7/1 day averages (EUR), which is
only used for direction.
"""

from __future__ import annotations

from typing import Any

VARIANT_LABELS = {
    "normal": "Normal",
    "reverse-holofoil": "Reverse Holo",
    "holofoil": "Holo",
    "1st-edition": "1st Edition",
    "1st-edition-holofoil": "1st Edition Holo",
}

# Below this price the 30-day % change is noise (a few cents read as +100%).
TREND_MIN_USD = 1.0

_META_KEYS = {"unit", "updated"}


def tcgplayer_variants(pricing: dict | None) -> dict[str, dict]:
    """Variant name -> TCGplayer price dict. The keys tell us which variants exist."""
    tp = (pricing or {}).get("tcgplayer") or {}
    return {k: v for k, v in tp.items() if k not in _META_KEYS and isinstance(v, dict)}


def market_usd(pricing: dict | None, variant: str | None) -> float | None:
    if not variant:
        return None
    return tcgplayer_variants(pricing).get(variant, {}).get("marketPrice")


def default_variant(pricing: dict | None) -> str | None:
    vs = tcgplayer_variants(pricing)
    if "normal" in vs:
        return "normal"
    return next(iter(vs), None)


def cardmarket_trend(pricing: dict | None, variant: str | None) -> dict[str, Any] | None:
    """30d -> 7d -> 1d Cardmarket averages and the % change across them.

    Holo and reverse holo use the "-holo" keys, except for holo-only cards
    (ex, illustration rares), whose averages live in the plain keys.
    """
    cm = (pricing or {}).get("cardmarket")
    if not cm:
        return None
    holo_only = "normal" not in tcgplayer_variants(pricing)
    suffix = "-holo" if variant and variant != "normal" and not holo_only else ""
    points = [cm.get(f"avg30{suffix}"), cm.get(f"avg7{suffix}"), cm.get(f"avg1{suffix}")]
    if any(p is None for p in points):
        points = [cm.get("avg30"), cm.get("avg7"), cm.get("avg1")]
    if any(p is None for p in points):
        return None
    pct = (points[2] - points[0]) / points[0] * 100 if points[0] else 0.0
    return {"points_eur": points, "pct": round(pct, 2)}


def price_summary(pricing: dict | None) -> dict[str, Any]:
    """Everything the UI needs about a card's price, per variant."""
    tp = (pricing or {}).get("tcgplayer") or {}
    variants = {}
    for name, p in tcgplayer_variants(pricing).items():
        market = p.get("marketPrice")
        trend = cardmarket_trend(pricing, name)
        variants[name] = {
            "label": VARIANT_LABELS.get(name, name),
            "market": market,
            "low": p.get("lowPrice"),
            "mid": p.get("midPrice"),
            "high": p.get("highPrice"),
            "trend": trend,
            # The UI hides the trend on cheap cards, but the data is still here.
            "show_trend": trend is not None and market is not None and market >= TREND_MIN_USD,
        }
    return {
        "currency": "USD",
        "updated": tp.get("updated"),
        "default_variant": default_variant(pricing),
        "variants": variants,
    }
