import httpx
import pytest

from scanner.tcgdex import NotFound, TCGdex, TCGdexError


async def _no_sleep(_):
    pass


def _client(responses, calls):
    """TCGdex client whose transport replays `responses` in order."""
    def handler(request):
        calls.append(str(request.url))
        return responses[min(len(calls) - 1, len(responses) - 1)]
    return TCGdex(base="https://example.test/v2/en", transport=httpx.MockTransport(handler), sleep=_no_sleep, max_retries=4)


async def test_retries_through_503s():
    calls = []
    api = _client([httpx.Response(503), httpx.Response(502), httpx.Response(200, json={"id": "me06-001"})], calls)
    async with api:
        assert await api.card("me06-001") == {"id": "me06-001"}
    assert len(calls) == 3


async def test_retries_non_json_body():
    calls = []
    api = _client([httpx.Response(200, text="no available server"), httpx.Response(200, json={"ok": 1})], calls)
    async with api:
        assert await api.get_json("cards/x") == {"ok": 1}


async def test_404_is_not_retried():
    calls = []
    api = _client([httpx.Response(404)], calls)
    async with api:
        with pytest.raises(NotFound):
            await api.card("nope")
    assert len(calls) == 1


async def test_gives_up_after_max_retries():
    calls = []
    api = _client([httpx.Response(503)], calls)
    async with api:
        with pytest.raises(TCGdexError):
            await api.card("me06-001")
    assert len(calls) == 4


async def test_download_writes_atomically(tmp_path):
    calls = []
    api = _client([httpx.Response(503), httpx.Response(200, content=b"RIFFwebp")], calls)
    dest = tmp_path / "img" / "me06-001.webp"
    async with api:
        await api.download("https://example.test/img/high.webp", dest)
    assert dest.read_bytes() == b"RIFFwebp"
    assert not dest.with_suffix(".webp.part").exists()
