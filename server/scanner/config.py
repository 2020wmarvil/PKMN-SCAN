"""Paths and settings. Override the data location with SCANNER_DATA_DIR."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SCANNER_DATA_DIR", REPO_ROOT / "data"))
DB_PATH = DATA_DIR / "cards.sqlite"
IMAGES_DIR = DATA_DIR / "images"

TCGDEX_BASE = "https://api.tcgdex.net/v2/en"
USER_AGENT = "PokemonCardScanner/0.1 (personal project)"

# "Modern" = Scarlet & Violet and Mega Evolution. Add "swsh" for Sword & Shield.
DEFAULT_SERIES = ("sv", "me")

# Re-fetch a card's prices when our cached copy is older than this.
PRICE_MAX_AGE_HOURS = 24
