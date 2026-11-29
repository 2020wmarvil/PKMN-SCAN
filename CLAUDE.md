# PokemonCardScanner

Local webcam app that identifies modern English Pokémon cards in real time and shows their market value, built for opening packs live.

## Git workflow
- Do all work on the `dev` branch. Never commit directly to `main`.
- Changes reach `main` only through pull requests from `dev` against `main`.

## Where things are
- `docs/DECISIONS.md`: scope, stack, data source, and design decisions (with the reasoning). Update it when a decision changes.
- `docs/ROADMAP.md`: build phases.
- `mockups/`: clickable HTML mockups. `mockups/i-pack-slots.html` is the chosen UI design.
- `server/`: Python backend (FastAPI, SQLite cache, card data sync, computer vision).

## Data
- Card data and prices come from TCGdex (`https://api.tcgdex.net/v2/en`). It returns intermittent 503s, so always go through the local cache and retry with backoff.
