# Roadmap

Hardware: RTX 3080 (12 GB), i9-12900KS, 64 GB RAM, Logitech C920 webcam (1080p, autofocus).

## Phase 1: Card data and local cache (done)
Code in `server/scanner/` (`tcgdex.py`, `db.py`, `pricing.py`, `sync.py`, `api.py`). Usage in the README.
- Python project (FastAPI server) and SQLite cache.
- Sync script: pull every modern English set and card from TCGdex with retry/backoff, store metadata + prices, download card images (low res for the index).
- Price refresh on demand (cached, refreshed daily).

## Phase 2: Find and flatten the card (done)
Code in `server/scanner/vision/` (`sam_detect.py`, `detect.py`, `tracker.py`, `session.py`), WebSocket `/ws/scan`, debug page `/debug`.
- Browser streams frames to the local server (WebSocket).
- Target box on screen; MobileSAM segments the card held inside it (classic OpenCV detector as fallback), then perspective-warp to a flat 630x880 image.
- "Held steady" detection so each card is scanned once, and "card changed" detection so the next one triggers.
- Debug page showing the raw frame, detected corners and the warped card.
- Verified live on the face cam with real hand-held cards.

## Phase 3: Identify the card (built, testing on more real cards pending)
Code in `server/scanner/ident/` (`augment.py`, `model.py`, `train.py`, `index.py`, `identify.py`).
- DINOv2-small fine-tuned on the cached scans with simulated webcam damage; embedding index of every scan.
- Nearest-neighbour match on the flattened card (both orientations), confidence from the softmax over neighbours.
- Reprints with identical art: the pack's set (learned from the other cards in the pack), then the set code / number strip.
- Accuracy check against more real cards (a full pack or two, recorded).

## Phase 4: The real UI (mockup I) (built, testing with real packs pending)
Code in `web/` (Vite + TypeScript, no framework) and `server/scanner/packs.py`.
- Port mockup I to Vite + TypeScript, wired to the server over WebSocket.
- Live webcam, reveal on lock, 10 pack slots, KPIs, tooltips, summary screen.
- Variant without detection: the price list says which variants exist; default to the most likely one and let the user switch it with one click (mockup I's variant switch).
- Correcting a wrong match: hover-only "replace" button on the revealed card opening a card search (mockup N). Save corrections as labelled captures.
- Save the tracked frames of every scanned card with its final card and variant (after any fix), as labelled real captures for the identifier.
- Session history saved to SQLite.
