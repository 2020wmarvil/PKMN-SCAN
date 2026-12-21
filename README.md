# PKMN//SCAN

Hold a card up to your webcam and see what it is and what it's worth. Built for opening packs live: every pull gets a reveal, and the pack's total value adds up as you go.

Local only. Modern English cards (Scarlet & Violet and Mega Evolution). Prices from TCGplayer via [TCGdex](https://tcgdex.dev).

Status: phase 4 of the [roadmap](docs/ROADMAP.md) (the real UI). Cards are found, identified and priced live; variants are guessed until phase 5. See [docs/DECISIONS.md](docs/DECISIONS.md) for why things are the way they are, and open `mockups/index.html` for the UI designs.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/) 20+.

```sh
cd server
uv sync
cd ../web
npm install
npm run build   # writes the UI to server/static/app
```

## Sync card data

Downloads every set, card, price and card image into `data/` (SQLite + webp images). Resumable: if TCGdex flakes out, run it again and it picks up what's missing.

```sh
uv run python -m scanner.sync                 # Scarlet & Violet + Mega Evolution
uv run python -m scanner.sync --sets me06     # a single set
uv run python -m scanner.sync --series swsh   # add Sword & Shield
uv run python -m scanner.sync --refresh       # re-fetch everything (fresh prices)
```

## Train the card identifier

After a sync, train the image model and build the index (about 6 minutes on an RTX 3080, plus 15 seconds for the index). Stop the API server first if the GPU has 12 GB or less.

```sh
uv run python -m scanner.ident.train    # writes data/models/card_embedder.pt
uv run python -m scanner.ident.index    # writes data/ident/index.npz
```

Rebuild the index after a sync adds new cards. Retrain when many new cards arrive (a new set or two). To track accuracy on your own cards, list real captures in `data/ident/real_labels.json` as `{"capture file name": "card id"}`. Training then reports how many of them it gets right.

## Run the API

```sh
uv run uvicorn scanner.api:app --reload --port 8000
```

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Counts of cached sets and cards |
| `GET /api/sets` | Cached sets, newest first |
| `GET /api/search?q=eevee` | Search cached cards by name, printed number (`078`, `078/103`) or both (`eevee 078`) |
| `GET /api/cards/{id}/info` | The card summary a scan returns (set, prices per variant, attacks...). `?refresh=true` re-fetches stale prices first |
| `GET /api/cards/{id}` | Card details, price summary per variant, price history. Prices older than 24h are re-fetched; if TCGdex is down you get the cached copy with `stale: true` |
| `GET /api/cards/{id}/image` | Cached card image |
| `GET/POST /api/packs`, `GET /api/packs/latest`, `POST /api/packs/{id}/finish` | Opened packs (session history) |
| `POST /api/packs/{id}/pulls`, `PATCH/DELETE /api/pulls/{id}` | Cards pulled from a pack; PATCH replaces the card or sets the variant |

## The scanner UI

With the API running, open http://localhost:8000/ and allow camera access. Hold each card of a pack up to the webcam, one at a time:

- The card is outlined (amber while it's found, green once captured), then revealed on the right with its price and lands in the next of the 10 pack slots.
- **Wrong card?** Hover the revealed card and press **replace**, then search by name or the number printed on the card. **remove** drops a card that isn't from this pack. Click any slot to bring that card back up.
- **Variant**: guessed from which variants exist and the slot (cards 8 and 9 of a modern pack are the reverse holos), marked GUESS. Click another variant to change it.
- **finish** shows the pack summary (also shown after the 10th card); Enter starts the next pack. Packs and their cards are saved, and a reload resumes the open pack.
- **mirror** flips the preview only. Showing the same card twice in a row is ignored.
- Every captured card's frames are saved to `data/scans/<id>/` (card crops only, about 25 small images) with a `label.json` holding the final card and variant. Replaced cards are also added to `data/captures/` and `data/ident/real_labels.json`, which training uses as its real-world check.

For UI work, `npm run dev` in `web/` serves it with hot reload on http://localhost:5173 (proxying to the API on :8000).

## Vision debug page

With the API running, open http://localhost:8000/debug and allow camera access. Hold a card up to the webcam:

- **Amber outline**: card found, waiting for it to be held steady and sharp. The green bar along the top edge is the steadiness progress.
- Hold the card up anywhere in view. The state shows **search** (looking over the whole frame) or **track** (following a card). An optional target box limits the search to one area.
- **Green outline + flash**: card captured. Captures appear along the bottom and (with "save captures" on) are written to `data/captures/`.
- **Match**: the identified card, its prices per variant, the confidence, and how the printing was chosen when several printings share the art. **New pack** forgets which set the current pack is from.
- **Mask**: what the detector sees.
- **Tracker settings**: sliders change the steadiness, sharpness and card-change thresholds live.

## Tests

```sh
uv run pytest
```
