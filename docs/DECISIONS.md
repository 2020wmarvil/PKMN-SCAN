# Decisions and research notes

## Scope
- Personal curiosity project, runs locally only, desktop webcam (no phones, no hosting).
- Modern English cards. One card in frame at a time.
- Main use: opening packs live in front of the webcam and seeing each card's value plus the pack total.

## Stack
- Browser page (Vite + TypeScript) for webcam and UI.
- Local Python server (FastAPI): OpenCV for card detection and perspective warp, image embeddings (CLIP or DINOv2) for matching, OCR (EasyOCR or PaddleOCR) for the collector number as a tiebreaker.
- SQLite for the card/price cache and session history.

## Identification
Hybrid: detect card corners, warp flat, embedding nearest-neighbour search against an index built from TCGdex card images, then OCR the bottom-left collector number to pick the exact printing among reprints. UI shows the best match and a confidence %.

## Variants (normal / reverse holo / holo)
Must be detected, not guessed.
1. TCGplayer price keys tell us which variants exist for a card (TCGdex `variants` flags are unreliable for new sets, e.g. me06-001 says no reverse but has a reverse price).
2. On modern cards: reverse holo = foil everywhere except the art box, holo = foil only in the art box, normal = no foil.
3. Detect foil by temporal variance of brightness/colour across a few frames as the card moves (specular sparkle), measured per region of the warped card.
4. No source has reverse-holo images, so thresholds get tuned on our own webcam with real cards. Themed reverse patterns (Poké Ball / Master Ball) are a later step.

## Data source: TCGdex (`api.tcgdex.net/v2/en`)
Checked 2026-11-29.
- Free, has sets through Delta Reign (me06, released 2026-11-06) with images.
- Prices updated daily: TCGplayer (USD) low/mid/high/market per variant, Cardmarket (EUR) avg/low/trend plus avg1/avg7/avg30 (with `-holo` variants).
- Holo-only cards (ex, SIR) store Cardmarket averages in the plain keys, not `-holo`.
- Some cards have no price at all (me06-055 Nidoran♀). UI must handle "no price".
- Rarity labels are imprecise for some cards (uncommons shown as "Common").
- Intermittent 503 / "no available server" errors, so cache everything locally and retry with backoff.
- Images: `{image}/high.webp` (~77 KB), `{image}/low.webp` (~19 KB). A few cards have no `high.webp` but do have `high.png` or `low.webp`, so the sync falls back.
- No bulk endpoint includes prices (list endpoints are brief, GraphQL has no `pricing`), so the sync fetches each card. Full SV + ME sync takes about 4 minutes.

### Cache after the first full sync (2026-11-29)
30 sets, 5,137 cards (5,017 with TCGplayer prices), 387 MB of images, 21 MB SQLite.
253 cards have no image on TCGdex, so image matching can't find them: MEP Black Star Promos (112, all of them), SVP promos (34), My First Battle (34), 30th Classic Collection (30), basic energy sets (40), and 3 Mew cards in 30th Celebration. None of these come in normal booster packs except the energies, which aren't worth anything. If promos matter later, OCR of the collector number can still identify them.

Rejected: pokemontcg.io. TCGplayer prices were 6 weeks stale, the newest set has no prices, flaky 502s, and it appears to be winding down in favour of Scrydex (paid).

## Pricing and output
- Headline value: TCGplayer market price (USD) for the detected variant.
- Trend: Cardmarket 30d / 7d / 1d averages as a small sparkline and % change (EUR data, shown as direction only).
- Card metadata shown: set, number, rarity, illustrator, HP, type, stage, attacks/abilities, weakness, retreat, regulation mark, Pokédex number, release date.
- Session view with running pack total.

## Dropped
- Graded prices (no free, reliable database), centering estimates, match diagnostics, pack cost / profit.

## UI
Clickable mockups in `mockups/` (open `mockups/index.html`).
- Round 1 (A-D): C (terminal ledger) and D (pack reveal) were the favourites.
- Round 2 (E-G, C+D hybrids): E chosen. Black/amber terminal palette, "managing assets" feel, plus the dopamine of a big card reveal per pull.
- E's problems: ledger felt unpolished (shifting column widths, ugly scrollbar, small text, tiny art, no tooltips) and the webcam pip was small and awkward.
- Round 3 (H-J): polished E variants exploring the pack list (table / fixed slots / positions panel) and webcam placement (portrait panel / full-bleed background / side-by-side with the match).
- **Chosen: I (`mockups/i-pack-slots.html`).** Full-bleed webcam stage with the reveal overlaid on the right, 10 fixed pack slots along the bottom with totals and value-by-rarity, KPI header, tooltips and hover previews everywhere, summary screen on finish.
- Trends are hidden for cards under $1 (cent-level moves read as huge % swings).
