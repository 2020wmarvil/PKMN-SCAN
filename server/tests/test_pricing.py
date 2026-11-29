from scanner.pricing import cardmarket_trend, default_variant, market_usd, price_summary, tcgplayer_variants


def test_variants_come_from_tcgplayer_price_keys(cards):
    assert set(tcgplayer_variants(cards["me06-078"]["pricing"])) == {"normal", "reverse-holofoil"}
    assert set(tcgplayer_variants(cards["me06-138"]["pricing"])) == {"holofoil"}
    assert tcgplayer_variants(cards["me06-055"]["pricing"]) == {}
    assert tcgplayer_variants(None) == {}


def test_default_variant_prefers_normal(cards):
    assert default_variant(cards["me06-078"]["pricing"]) == "normal"
    assert default_variant(cards["me06-138"]["pricing"]) == "holofoil"
    assert default_variant(cards["me06-055"]["pricing"]) is None


def test_market_usd(cards):
    p = cards["me06-078"]["pricing"]
    assert market_usd(p, "reverse-holofoil") == p["tcgplayer"]["reverse-holofoil"]["marketPrice"]
    assert market_usd(p, "holofoil") is None
    assert market_usd(p, None) is None


def test_reverse_holo_trend_uses_holo_keys(cards):
    p = cards["me06-078"]["pricing"]
    cm = p["cardmarket"]
    assert cardmarket_trend(p, "reverse-holofoil")["points_eur"] == [cm["avg30-holo"], cm["avg7-holo"], cm["avg1-holo"]]
    assert cardmarket_trend(p, "normal")["points_eur"] == [cm["avg30"], cm["avg7"], cm["avg1"]]


def test_holo_only_card_trend_uses_plain_keys(cards):
    p = cards["me06-138"]["pricing"]
    cm = p["cardmarket"]
    t = cardmarket_trend(p, "holofoil")
    assert t["points_eur"] == [cm["avg30"], cm["avg7"], cm["avg1"]]
    assert t["pct"] == round((cm["avg1"] - cm["avg30"]) / cm["avg30"] * 100, 2)


def test_summary_hides_trend_on_cheap_cards(cards):
    s = price_summary(cards["me06-078"]["pricing"])
    assert s["default_variant"] == "normal"
    assert s["variants"]["normal"]["label"] == "Normal"
    assert s["variants"]["normal"]["show_trend"] is False  # well under $1

    big = price_summary(cards["me06-138"]["pricing"])
    assert big["variants"]["holofoil"]["market"] > 100
    assert big["variants"]["holofoil"]["show_trend"] is True


def test_summary_without_prices(cards):
    s = price_summary(cards["me06-055"]["pricing"])
    assert s["variants"] == {} and s["default_variant"] is None
