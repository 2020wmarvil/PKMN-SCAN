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

## Card detection (phase 2)
- The browser owns the webcam (Windows usually allows only one app on the C920) and streams JPEG frames over a WebSocket; one reply per frame gives natural backpressure.
- Coarse stage on a 640px copy: Canny (fixed thresholds 20/50, because brightness-relative thresholds lose the silver border on light desks) plus Otsu maps; each large contour starts from its min-area rectangle.
- Each side is fitted with RANSAC: lines must cover 40% of the side (rejects a thumb's arc) and the outermost well-supported line wins (rejects the card's inner border line). Sides are intersected, so rounded corners don't matter. Histogram-of-offsets fitting was tried first and failed because perspective tilts each edge relative to the starting rectangle.
- Fine stage repeats the side fit on full-resolution Canny edges.
- Synthetic test scenes (procedural cards on dark, wood, light and cloth backgrounds, with and without a thumb): 399/400 within 2% of true corners, median error 0.1-0.3% of the diagonal, 0/80 false positives on empty backgrounds, ~10 ms per frame at 720p and 1080p.
- Tracker locks after N steady frames when the flattened card is sharp enough; a card swap is detected by comparing normalised 32x45 thumbnails, so a new card slid in without an empty frame still triggers. Removing a card and showing it again locks again (packs can have duplicates).
- Known gaps: a card upside down is flattened upside down (phase 3 will match both orientations); sharpness threshold needs tuning on real cards.

### First real test (face cam) and the target box
- The webcam is a face cam pointed at the room (monitors, shelves, the user), and the user won't re-angle it. Cards are held up by hand: small in frame, edges broken by fingers, low contrast against a light shirt, and the C920 autofocus stays on the face.
- The detector found nothing on the held cards and repeatedly "captured" the monitors: a 16:9 screen on its side is 0.56 wide/tall, inside the old 35% aspect tolerance of 0.716.
- Changes:
  - **Target box**: a card-shaped box on screen (size and position adjustable); only the box plus a 15% margin is searched, so the room is ignored and the card is processed at higher resolution. Cards cut off by the search edge are rejected.
  - Aspect tolerance 35% -> 20%, and quads must be upright (long sides within 45 degrees of vertical). A card's art box (landscape, ~1.47) rotated 90 degrees looks exactly card-shaped, so this also rejects art boxes.
  - Candidates are scored by edge coverage (how much of the outline lies on real image edges), and a card-like quad just inside another one gives way to the outer one (the card's inner border is a crisp card-shaped rectangle).
  - In target mode, extra candidates come from the strongest and outermost lines near each side of the target box, including quads with one side inferred from the other three and the card's proportions (for an invisible edge).
  - Debug page: mirrored preview, target box sliders, frame recording to `data/frames/`, manual focus and zoom when the browser exposes them.
- Synthetic face-cam scenes (light shirt, head, monitors, thumb) still fail when two edges are invisible at once; those tests are marked xfail. Next step is tuning on recorded real frames.

### Real recording, and switching to MobileSAM
- First real recording (19 frames, 1920x1080, a Great Tusk held up in front of a hoodie, face, posters and monitors): the classic detector found **0/19**. The card shows as a solid block of edges, but its outline merges with the posters and the hand, so it's never a separate shape.
- **MobileSAM** (Segment Anything, via Ultralytics), prompted with points inside the target box: **19/19** whole-card masks, aspect 0.70-0.72 (true 0.716). A point on the art box is ambiguous, so SAM returns 3 masks per point and we keep the largest card-shaped one; 5 points spread over the box are batched into one call.
- Speed on the RTX 3080: ~55-60 ms per frame (SAM gets a 960 px copy; corners are refined on the full-res frame). The classic detector stays as a fallback when PyTorch isn't installed, and for full-frame search.
- Sharpness threshold measured on real cards: ~14 when held still, ~5 when motion-blurred, so the default is 8.
- The model (40 MB) downloads to `data/models/` on first use and is preloaded when the server starts.
- PyTorch 2.11 (CUDA 12.8 build) and Ultralytics are now dependencies; both are needed again in phase 3 for the matching index. Ultralytics is AGPL-3.0, which is fine for this open, personal project.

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
