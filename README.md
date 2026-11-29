# Pokémon Card Scanner

Hold a card up to your webcam and see what it is and what it's worth. Built for opening packs live: every pull gets a reveal, and the pack's total value adds up as you go.

Local only. Modern English cards (Scarlet & Violet and Mega Evolution). Prices from TCGplayer via [TCGdex](https://tcgdex.dev).

Status: phase 1 of the [roadmap](docs/ROADMAP.md) (card data cache and API). See [docs/DECISIONS.md](docs/DECISIONS.md) for why things are the way they are, and open `mockups/index.html` for the UI designs.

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

## Tests

```sh
uv run pytest
```
