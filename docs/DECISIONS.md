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
Detect the card, warp it flat, find the nearest card scan in an embedding index, then pick the exact printing among reprints with identical art. UI shows the best match and a confidence %. Details in "Card identification (phase 3)" below. OCR of the collector number was the original tiebreak plan, but on real captures the number is unreadable (see below).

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
### No target box (search, track, verify)
- Aiming at a box was hard: the preview is mirrored, so it's fiddly to line a card up with an on-screen box. The box is now optional and off by default.
- **Search**: with no card yet, SAM gets an 8x5 grid of point prompts over the whole frame (120 masks). Masks are screened on SAM's own 256x256 output (size 1-60% of the frame, fills >= 50% of its bounding box, not a duplicate) and only up to 8 survivors are upscaled and fitted.
- **Verify**: anything found by search must look like a real card to the identifier (nearest card scan similarity >= 0.6; real hand-held captures score 0.75-0.83). Posters and picture frames don't match any card scan.
- **Track**: once found, SAM is prompted on the card's previous position and only that area (plus half the card's size) counts. If tracking misses, the same frame is searched again.
- Recording: card found in 19/19 frames with no box, nothing on a frame with the card removed. Search ~75-90 ms per frame, tracking ~35-40 ms. End to end (headless Edge, recording as a fake webcam): locked and identified 0.17-0.22 s after the card appears.
- PyTorch 2.11 (CUDA 12.8 build) and Ultralytics are now dependencies; PyTorch is needed again in phase 3 for the matching model (plus timm for DINOv2). Ultralytics is AGPL-3.0, which is fine for this open, personal project.

## Card identification (phase 3)
- **Off-the-shelf embeddings aren't good enough.** On 400 TCGdex scans damaged to look like webcam captures (misaligned corners, blur, washed-out colour, colour cast, glare), the right art was the top match for DINOv2-small 41%, DINOv2-base 47%, CLIP ViT-B/16 64%. A plain comparison of blurred 24x34 thumbnails did better (88%): once the card is flattened, layout matters more than "meaning".
- **Fine-tuned DINOv2-small** (`vit_small_patch14_dinov2`, 224x308 input, 256-d unit embedding from CLS + mean patch token). Each step damages a batch of scans on the GPU (`augment.py`: misaligned warp, background in the rounded corners, foil rainbow, glare, fingers on an edge, washed-out exposure, white balance, anisotropic blur, resolution loss, noise) and a contrastive loss makes each damaged copy pick its own clean scan from the batch. 12 epochs, about 6 minutes on the 3080. A classification loss (CosFace, one class per card) collapsed: one image per class, 4,653 classes.
- Result: right art on **98.6%** of 1,000 damaged scans (seed separate from training), 99.3% in the top 5, and 4/4 real captures. About 8 ms per card. Upside-down cards are matched by also trying the capture turned 180 degrees.
- **Reprints with identical art** (436 scans, e.g. Professor's Research, Rescue Board, Turo's Scenario in sv04 and sv08.5): they form one "art group" (thumbnail correlation > 0.95) and share a class in training. The printing is chosen by:
  1. **The pack's set.** Every card in a booster pack comes from one set, so the session counts the sets of confident matches (that didn't rely on this rule), and a reprint resolves to that set. "New pack" resets it.
  2. **The set code / number strip** at the bottom left, compared by normalised correlation (blurred, searched over ±5% shifts for warp error). On real captures the right printing wins, but by only 1-2%, and on a blurry capture every printing scores the same. So the strip only counts when it matches well (score 0.6-0.85 maps to no-to-full weight), otherwise the result is labelled a guess.
- **OCR dropped as the tiebreak**: the C920 focuses on the face, and the collector number in a capture is a smudge (readable on 1 of 4 test captures). Manual focus at card distance (debug page) might change that.
- Real captures so far (Prismatic Evolutions: Rescue Board, Turo's Scenario, Professor's Research (Sycamore), Roto-Stick): 4/4 exact printing.

## Variants (normal / reverse holo / holo)
Moved to the last phase (2026-11-29): no foil cards on hand to train or test with.
1. TCGplayer price keys tell us which variants exist for a card (TCGdex `variants` flags are unreliable for new sets, e.g. me06-001 says no reverse but has a reverse price). Usually only two are possible: commons/uncommons are normal or reverse holo, rares are holo or reverse holo.
2. On modern cards: reverse holo = foil everywhere except the art box, holo = foil only in the art box, normal = no foil.
3. The identity model can't do it: its training adds fake foil and glare as damage to ignore, and the TCGdex scans are flat with one image per card, so the embedding is deliberately blind to foil. Variant detection gets its own small classifier.
4. A single frame is sometimes enough (foil texture shows when the light catches it), but a flat card under even light looks like a normal print at webcam resolution. The tracker already sees 25+ frames a second while the card is held, so per-frame scores are voted over about half a second at no cost to the lock; the variant fills in just after the name and price.
5. Data: no source has reverse-holo images. Every booster has reverse holo slots, so the plan is to save the frames of every scanned card with its final variant (after the user's one-click fix) and train on those. Normal cards on hand are the negatives. Synthetic foil (the augmentation's rainbow painted onto the border or art box) can warm-start a classifier but isn't trusted until checked on real foils.
6. Until then: default from the price list plus the pack slot order (commons, uncommons, reverse holo slots, rare), and a one-click variant switch in the UI.
7. Themed reverse patterns (Poké Ball / Master Ball) are a later step.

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
- Round 4 (K-M, built on I): correcting a wrong match. All three offer the camera capture, the scanner's next-best guesses (real nearest neighbours from the trained index), other printings with the same art, search by name or by the number printed on the card (scoped to the pack's set or all sets), confirm, rescan, remove, and undo. Every correction is saved with its capture as a labelled example for accuracy tests and retraining. K: inline strip in the reveal panel. L: full-screen side-by-side picker. M: popover on the pack slot.
- **K-M rejected.** No suggestions or guesses in the UI. **Chosen: N (`mockups/n-replace.html`)**: a "replace" button that only appears when hovering the revealed card, opening a search over every card (name or printed number) on top of the card. Picking a result replaces the card.

### The real UI (phase 4)
- Vite + TypeScript without a framework: the mockups are template strings plus a few event handlers, so the port stays close to them. The build goes to `server/static/app` (gitignored) and the API serves it at `/`.
- The server owns the data (packs, pulls, corrections in SQLite), the browser owns the flow: on a lock it records a pull, and it tells the scan session the pack's sets so reprint choice follows corrections.
- Showing the same card again right after it was added (or after it was replaced) is skipped; two identical cards back to back in a pack are rare enough to add by hand. Every lock that doesn't become a pull has its saved frames discarded.
- Added to N: a **remove** button next to replace, for a card that isn't from the pack.
- Variant chip says GUESS (or SET once the user picks one) instead of the mockup's DETECTED, until phase 5.
- Frames of every captured card are saved (`data/scans/`) with their final label, to build the foil training set and more real captures for the identifier.
