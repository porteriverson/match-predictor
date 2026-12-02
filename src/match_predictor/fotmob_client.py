from __future__ import annotations

import json
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

from match_predictor.paths import FOTMOB_RAW_DIR, PL_LEAGUE_ID, ensure_dirs

WEB_BASE_URL = "https://www.fotmob.com"
PL_LEAGUE_PAGE = f"{WEB_BASE_URL}/leagues/{PL_LEAGUE_ID}/overview/premier-league"
DEFAULT_TIMEOUT = 30
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Referer": "https://www.fotmob.com/",
}


class FotmobError(RuntimeError):
    """Raised when a FotMob page request or payload parse fails."""


class FotmobRateLimitError(FotmobError):
    """Raised when Fotmob rate-limits or blocks the client."""


class _NextDataParser(HTMLParser):
    """Collect the contents of the Next.js hydration script."""

    def __init__(self) -> None:
        super().__init__()
        self._in_next_data = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script" and dict(attrs).get("id") == "__NEXT_DATA__":
            self._in_next_data = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_next_data:
            self._in_next_data = False

    def handle_data(self, data: str) -> None:
        if self._in_next_data:
            self.parts.append(data)


class FotmobClient:
    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: int = DEFAULT_TIMEOUT,
        cache_dir: Path | None = None,
        max_retries: int = 4,
    ) -> None:
        self.session = session or requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        self.timeout = timeout
        self.cache_dir = cache_dir or FOTMOB_RAW_DIR
        self.max_retries = max_retries
        ensure_dirs()

    def save_json(self, name: str, payload: Any) -> Path:
        path = self.cache_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def get_league(
        self,
        league_id: int = PL_LEAGUE_ID,
        season: str | None = None,
    ) -> dict[str, Any]:
        if league_id != PL_LEAGUE_ID:
            raise FotmobError(
                f"No public page mapping configured for FotMob league {league_id}"
            )
        params = {"season": season} if season else None
        payload = self._get_page_props(PL_LEAGUE_PAGE, params=params)
        if not isinstance(payload.get("fixtures"), dict):
            raise FotmobError(f"FotMob league page has no fixture data: {PL_LEAGUE_PAGE}")
        return payload

    def _get_page_props(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fetch a FotMob page and return its embedded Next.js page props."""
        parsed_url = urlparse(url)
        if parsed_url.scheme != "https" or parsed_url.hostname not in {
            "fotmob.com",
            "www.fotmob.com",
        }:
            raise FotmobError(f"Unexpected FotMob page URL: {url}")

        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    headers=DEFAULT_HEADERS,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise FotmobError(f"FotMob page request failed: {url}") from exc
                time.sleep(min(2**attempt, 30))
                continue

            if response.status_code in {429, 503}:
                if attempt >= self.max_retries:
                    raise FotmobRateLimitError(
                        f"FotMob page was rate-limited: {url} "
                        f"status={response.status_code}"
                    )
                retry_after = response.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else min(5 * (2**attempt), 60)
                except ValueError:
                    wait = min(5 * (2**attempt), 60)
                time.sleep(wait)
                continue
            break

        if response is None:
            raise FotmobError(f"FotMob page request failed: {url}")
        if response.status_code >= 400:
            raise FotmobError(
                f"FotMob page request failed: {url} status={response.status_code}"
            )

        parser = _NextDataParser()
        parser.feed(response.text)
        if not parser.parts:
            raise FotmobError(f"FotMob page has no __NEXT_DATA__ payload: {url}")
        try:
            next_data = json.loads("".join(parser.parts))
        except ValueError as exc:
            raise FotmobError(f"FotMob page has invalid __NEXT_DATA__: {url}") from exc

        page_props = ((next_data.get("props") or {}).get("pageProps"))
        if not isinstance(page_props, dict):
            raise FotmobError(f"Unexpected __NEXT_DATA__ payload: {url}")
        return page_props

    def get_match_page(
        self,
        match_id: int | str,
        page_url: str,
    ) -> dict[str, Any]:
        """Fetch the match page and return its server-rendered page props."""
        url = urljoin(WEB_BASE_URL, page_url.split("#", 1)[0])
        page_props = self._get_page_props(url)
        if not isinstance(page_props.get("content"), dict):
            raise FotmobError(f"Unexpected __NEXT_DATA__ payload for match {match_id}")

        actual_id = (
            (page_props.get("general") or {}).get("matchId")
            or ((page_props.get("content") or {}).get("lineup") or {}).get("matchId")
        )
        if actual_id is not None and str(actual_id) != str(match_id):
            raise FotmobError(
                f"FotMob page URL resolved to match {actual_id}, expected {match_id}"
            )
        return page_props

    def get_match_data(
        self,
        match_id: int | str,
        page_url: str | None = None,
    ) -> dict[str, Any]:
        """Fetch match data from the public match page's embedded JSON."""
        if not page_url:
            raise FotmobError(f"No match page URL is available for match {match_id}")
        return self.get_match_page(match_id, page_url)
