import json
from pathlib import Path

import pytest

from scanner import config

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def tmp_data_dir(tmp_path, monkeypatch):
    """Every test gets its own empty data directory."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "cards.sqlite")
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr(config, "PRELOAD_MODELS", False)
    return tmp_path


@pytest.fixture
def cards() -> dict[str, dict]:
    """Real TCGdex card JSON (fetched 2026-11-29): Eevee (normal + reverse),
    Mega Rayquaza ex SIR (holo only), Nidoran F (no prices)."""
    data = json.loads((FIXTURES / "cards.json").read_text(encoding="utf-8"))
    return {c["id"]: c for c in data}


@pytest.fixture
def delta_reign() -> dict:
    return {
        "id": "me06", "name": "Delta Reign", "releaseDate": "2026-11-06",
        "cardCount": {"official": 103, "total": 141},
        "serie": {"id": "me", "name": "Mega Evolution"},
        "cards": [{"id": "me06-055"}, {"id": "me06-078"}, {"id": "me06-138"}],
    }
