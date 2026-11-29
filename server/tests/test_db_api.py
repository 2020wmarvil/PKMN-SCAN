import json

import httpx
import pytest
from fastapi.testclient import TestClient

from scanner import db, sync
from scanner.api import app
from scanner.tcgdex import TCGdex, TCGdexError


@pytest.fixture
def seeded(cards, delta_reign):
    conn = db.connect()
    db.upsert_set(conn, delta_reign)
    for c in cards.values():
        db.upsert_card(conn, c)
    conn.commit()
    return conn


def test_upsert_stores_card_prices_and_snapshots(seeded, cards):
    got = db.get_card(seeded, "me06-078")
    assert got["card"]["name"] == "Eevee"
    assert got["card"]["pricing"] == cards["me06-078"]["pricing"]
    variants = {r["variant"] for r in db.price_history(seeded, "me06-078")}
    assert variants == {"normal", "reverse-holofoil"}
    assert db.price_history(seeded, "me06-055") == []
    assert db.counts(seeded) == {"sets": 1, "cards": 3, "priced_cards": 2}


def test_upsert_is_idempotent_per_day(seeded, cards):
    db.upsert_card(seeded, cards["me06-078"])
    assert len(db.price_history(seeded, "me06-078")) == 2


def test_search_and_list_sets(seeded):
    assert [r["id"] for r in db.search_cards(seeded, "rayquaza")] == ["me06-138"]
    [s] = db.list_sets(seeded)
    assert s["id"] == "me06" and s["cached_cards"] == 3 and s["series_name"] == "Mega Evolution"


class FakeTCGdex:
    def __init__(self, card=None, error=None):
        self.card_json, self.error, self.calls = card, error, 0

    async def card(self, card_id):
        self.calls += 1
        if self.error:
            raise self.error
        return self.card_json

    async def aclose(self):
        pass


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_card_endpoint_serves_fresh_cache_without_network(seeded, client):
    app.state.tcgdex = fake = FakeTCGdex(error=AssertionError("should not be called"))
    r = client.get("/api/cards/me06-138").json()
    assert fake.calls == 0
    assert r["card"]["name"] == "Mega Rayquaza ex"
    assert r["set"]["name"] == "Delta Reign"
    assert r["price"]["default_variant"] == "holofoil"
    assert r["stale"] is False


def test_card_endpoint_falls_back_to_cache_when_tcgdex_down(seeded, client):
    seeded.execute("UPDATE cards SET fetched_at = '2020-01-01T00:00:00+00:00'")
    seeded.commit()
    app.state.tcgdex = FakeTCGdex(error=TCGdexError("503"))
    r = client.get("/api/cards/me06-078").json()
    assert r["stale"] is True and "503" in r["refresh_error"]
    assert r["price"]["variants"]["reverse-holofoil"]["market"] is not None


def test_card_endpoint_refreshes_stale_prices(seeded, client, cards):
    seeded.execute("UPDATE cards SET fetched_at = '2020-01-01T00:00:00+00:00'")
    seeded.commit()
    fresh = json.loads(json.dumps(cards["me06-078"]))
    fresh["pricing"]["tcgplayer"]["normal"]["marketPrice"] = 9.99
    app.state.tcgdex = FakeTCGdex(card=fresh)
    r = client.get("/api/cards/me06-078").json()
    assert r["stale"] is False
    assert r["price"]["variants"]["normal"]["market"] == 9.99


def test_unknown_card_and_missing_image(seeded, client):
    app.state.tcgdex = FakeTCGdex(error=TCGdexError("503"))
    assert client.get("/api/cards/nope-001").status_code == 503
    assert client.get("/api/cards/me06-078/image").status_code == 404
    assert client.get("/api/health").json()["cards"] == 3


async def test_sync_set_fetches_cards_and_images(cards, delta_reign):
    def handler(request):
        path = request.url.path
        if path.endswith("/sets/me06"):
            return httpx.Response(200, json=delta_reign)
        if "/cards/" in path:
            card_id = path.rsplit("/", 1)[1]
            if card_id == "me06-055":
                return httpx.Response(503)  # always failing card
            return httpx.Response(200, json=cards[card_id])
        if "/138/" in path:  # like sv03.5-163: no high.webp, but a high.png
            return httpx.Response(200, content=b"png") if path.endswith("/high.png") else httpx.Response(404)
        if path.endswith("/high.webp"):
            return httpx.Response(200, content=b"img")
        return httpx.Response(404)

    async def no_sleep(_):
        pass

    conn = db.connect()
    async with TCGdex(base="https://example.test/v2/en", transport=httpx.MockTransport(handler), sleep=no_sleep, max_retries=2) as api:
        r = await sync.sync_set(api, conn, "me06", refresh=False, images=True)
        assert (r.cards_total, r.cards_fetched, r.cards_failed) == (3, 2, ["me06-055"])
        assert (r.images_downloaded, r.images_failed) == (2, [])
        assert db.find_image("me06-078", "me06").read_bytes() == b"img"
        assert db.find_image("me06-138", "me06").suffix == ".png"

        # Second run only retries what is missing.
        again = await sync.sync_set(api, conn, "me06", refresh=False, images=True)
        assert (again.cards_fetched, again.images_downloaded) == (0, 0)


async def test_image_missing_everywhere_is_not_a_failure(cards, delta_reign):
    def handler(request):
        path = request.url.path
        if path.endswith("/sets/me06"):
            return httpx.Response(200, json=delta_reign | {"cards": [{"id": "me06-078"}]})
        if "/cards/" in path:
            return httpx.Response(200, json=cards["me06-078"])
        return httpx.Response(404)  # no image in any format, like 30th-B Mew

    async def no_sleep(_):
        pass

    conn = db.connect()
    async with TCGdex(base="https://example.test/v2/en", transport=httpx.MockTransport(handler), sleep=no_sleep, max_retries=2) as api:
        r = await sync.sync_set(api, conn, "me06", refresh=False, images=True)
    assert (r.images_downloaded, r.images_missing, r.images_failed) == (0, 1, [])
