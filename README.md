# PKMN//SCAN

Hold a card up to your webcam and see what it is and what it's worth. Built for opening packs live: every pull gets a reveal, and the pack's total value adds up as you go.

Local only. Modern English cards (Scarlet & Violet and Mega Evolution). Prices from TCGplayer via [TCGdex](https://tcgdex.dev).

Status: phase 2 of the [roadmap](docs/ROADMAP.md) (finding and flattening the card in the webcam image). See [docs/DECISIONS.md](docs/DECISIONS.md) for why things are the way they are, and open `mockups/index.html` for the UI designs.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```sh
cd server
uv sync
```

## Sync card data

Downloads every set, card, price and card image into `data/` (SQLite + webp images). Resumable: if TCGdex flakes out, run it again and it picks up what's missing.

```sh
uv run python -m scanner.sync                 # Scarlet & Violet + Mega Evolution
uv run python -m scanner.sync --sets me06     # a single set
uv run python -m scanner.sync --series swsh   # add Sword & Shield
uv run python -m scanner.sync --refresh       # re-fetch everything (fresh prices)
```

## Run the API

```sh
uv run uvicorn scanner.api:app --reload --port 8000
```

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Counts of cached sets and cards |
| `GET /api/sets` | Cached sets, newest first |
| `GET /api/search?q=eevee` | Search cached cards by name |
| `GET /api/cards/{id}` | Card details, price summary per variant, price history. Prices older than 24h are re-fetched; if TCGdex is down you get the cached copy with `stale: true` |
| `GET /api/cards/{id}/image` | Cached card image |

## Vision debug page

With the API running, open http://localhost:8000/debug and allow camera access. Hold a card up to the webcam:

- **Amber outline**: card found, waiting for it to be held steady and sharp. The green bar along the top edge is the steadiness progress.
- **Green outline + flash**: card captured. Captures appear along the bottom and (with "save captures" on) are written to `data/captures/`.
- **Edge map**: what the detector sees. If the card's outline isn't a clean closed shape here, try a darker, plainer background or more light.
- **Tracker settings**: sliders change the steadiness, sharpness and card-change thresholds live.

## Tests

```sh
uv run pytest
```
