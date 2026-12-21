# PKMN//SCAN

Open Pokémon packs on camera and see what every pull is worth. Hold a card up to the webcam and it's identified in under 0.2 seconds, revealed with its market price, and added to the pack's running total.

![A finished pack: Umbreon ex revealed at $1,106, the ten pulls along the bottom](docs/img/hero.jpg)

- **Every modern English card.** Scarlet & Violet and Mega Evolution, around 5,000 cards, prices from TCGplayer via [TCGdex](https://tcgdex.dev).
- **No aiming.** The card is found anywhere in the frame and followed as it moves.
- **Fully local.** Runs on your own GPU; the only network call is a daily price refresh.
- **One-click fixes.** Replace a wrong match by name or printed number, and switch the variant (normal, reverse holo, holo).
- **Pack history.** Every pack and pull is saved.

## How it works

![Webcam crops of four cards next to the exact printings they were matched to](docs/img/matches.jpg)

1. **Find.** MobileSAM segments the card from each webcam frame, then follows it from frame to frame.
2. **Flatten.** The card's corners are warped to a straight-on 630x880 image.
3. **Identify.** A DINOv2 model, fine-tuned on every card scan with simulated webcam damage (blur, glare, foil, fingers, bad white balance), embeds the crop and finds its nearest card. Reprints with identical art are told apart by the pack's other cards or the set code printed on the card.
4. **Lock.** Two sharp frames in a row that agree on the card (or a steady hold) capture it.

<table><tr>
<td><img src="docs/img/replace.jpg" alt="Replacing a card by searching for it"></td>
<td><img src="docs/img/summary.jpg" alt="The pack summary screen"></td>
</tr><tr>
<td align="center">Wrong card? Hover it and search.</td>
<td align="center">Pack summary</td>
</tr></table>

## Quick start

Needs an NVIDIA GPU (built on an RTX 3080), [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/) 20+.

```sh
cd server
uv sync
uv run python -m scanner.sync           # card data, prices and images (resumable, --help for options)
uv run python -m scanner.ident.train    # identifier, about 6 minutes
uv run python -m scanner.ident.index    # card index, about 15 seconds
cd ../web && npm install && npm run build && cd ../server
uv run uvicorn scanner.api:app --port 8000
```

Open http://localhost:8000 and allow camera access.

- Rebuild the index after a sync adds cards; retrain after a new set or two.
- `npm run dev` in `web/` serves the UI with hot reload on :5173.
- http://localhost:8000/debug shows the detector at work; http://localhost:8000/docs lists the API.
- Tests: `uv run pytest` in `server/`.

## More

- [docs/DECISIONS.md](docs/DECISIONS.md): why things are built the way they are.
- [docs/ROADMAP.md](docs/ROADMAP.md): build phases.
- `mockups/index.html`: the UI design rounds.
