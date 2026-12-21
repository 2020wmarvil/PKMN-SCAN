# PKMN//SCAN

Local webcam app that identifies modern English Pokémon cards in real time and shows their market value, built for opening packs live.

## Git workflow
- Do all work on the `dev` branch. Never commit directly to `main`.
- Changes reach `main` only through pull requests from `dev` against `main`.

## Where things are
- `web/`: the scanner UI (Vite + TypeScript, no framework). `npm run build` writes it to `server/static/app`.
- `docs/img/`: README screenshots.
- `server/`: Python backend (FastAPI, SQLite cache, card data sync, computer vision).

## Data
- Card data and prices come from TCGdex (`https://api.tcgdex.net/v2/en`). It returns intermittent 503s, so always go through the local cache and retry with backoff.
