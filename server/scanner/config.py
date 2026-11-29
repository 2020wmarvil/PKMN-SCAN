"""Paths and settings. Override the data location with SCANNER_DATA_DIR."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SCANNER_DATA_DIR", REPO_ROOT / "data"))
DB_PATH = DATA_DIR / "cards.sqlite"
IMAGES_DIR = DATA_DIR / "images"
# Model weights (MobileSAM, later the matcher). Separate so tests with a temp DATA_DIR reuse them.
MODELS_DIR = Path(os.environ.get("SCANNER_MODELS_DIR", DATA_DIR / "models"))

TCGDEX_BASE = "https://api.tcgdex.net/v2/en"
USER_AGENT = "PokemonCardScanner/0.1 (personal project)"

# "Modern" = Scarlet & Violet and Mega Evolution. Add "swsh" for Sword & Shield.
DEFAULT_SERIES = ("sv", "me")

# Re-fetch a card's prices when our cached copy is older than this.
PRICE_MAX_AGE_HOURS = 24

# Load vision models when the server starts (off in tests).
PRELOAD_MODELS = os.environ.get("SCANNER_PRELOAD_MODELS", "1") == "1"
