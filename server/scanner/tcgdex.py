"""Async TCGdex client with retry and backoff.

TCGdex intermittently answers with 503s, 502s or a plain-text
"no available server" body, so every request retries with exponential
backoff and jitter before giving up.
"""

from __future__ import annotations

import asyncio
import random
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from .config import TCGDEX_BASE, USER_AGENT


class TCGdexError(Exception):
    """Gave up after all retries."""


class NotFound(TCGdexError):
    """The resource does not exist (404). Not retried."""


class _Retryable(Exception):
    pass


class TCGdex:
    def __init__(
        self,
        base: str = TCGDEX_BASE,
        *,
        concurrency: int = 6,
        max_retries: int = 8,
        timeout: float = 40.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.base = base.rstrip("/")
        self.max_retries = max_retries
        self._sem = asyncio.Semaphore(concurrency)
        self._sleep = sleep
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            transport=transport,
        )

    async def __aenter__(self) -> "TCGdex":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(self, url: str) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                async with self._sem:
                    r = await self._client.get(url)
                if r.status_code == 404:
                    raise NotFound(url)
                if r.status_code == 429 or r.status_code >= 500:
                    raise _Retryable(f"HTTP {r.status_code}")
                r.raise_for_status()
                return r
            except (httpx.TransportError, _Retryable) as e:
                last = e
            if attempt < self.max_retries - 1:
                await self._sleep(min(30.0, 0.5 * 2**attempt) + random.uniform(0, 0.5))
        raise TCGdexError(f"{url}: gave up after {self.max_retries} tries ({last})")

    async def get_json(self, path: str) -> Any:
        url = f"{self.base}/{path.lstrip('/')}"
        last: Exception | None = None
        for attempt in range(self.max_retries):
            r = await self._request(url)
            try:
                return r.json()
            except ValueError as e:  # e.g. "no available server" with a 200
                last = e
            if attempt < self.max_retries - 1:
                await self._sleep(min(30.0, 0.5 * 2**attempt))
        raise TCGdexError(f"{url}: invalid JSON after {self.max_retries} tries ({last})")

    async def series(self, series_id: str) -> dict:
        return await self.get_json(f"series/{series_id}")

    async def set(self, set_id: str) -> dict:
        return await self.get_json(f"sets/{set_id}")

    async def card(self, card_id: str) -> dict:
        return await self.get_json(f"cards/{card_id}")

    async def download(self, url: str, dest: Path) -> None:
        """Download to dest atomically (write to .part, then rename)."""
        r = await self._request(url)
        if not r.content:
            raise TCGdexError(f"{url}: empty body")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
