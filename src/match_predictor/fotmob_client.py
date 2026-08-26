from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from match_predictor.paths import FOTMOB_RAW_DIR, PL_LEAGUE_ID, ensure_dirs

BASE_URL = "https://www.fotmob.com/api/data"
DEFAULT_TIMEOUT = 30
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": "https://www.fotmob.com/",
}


class FotmobError(RuntimeError):
    """Raised when a Fotmob API request fails."""


class FotmobRateLimitError(FotmobError):
    """Raised when Fotmob rate-limits or blocks the client."""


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

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{BASE_URL}/{path.lstrip('/')}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(min(2**attempt, 30))
                continue

            if response.status_code in {429, 503}:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else min(5 * (2**attempt), 60)
                except ValueError:
                    wait = min(5 * (2**attempt), 60)
                if attempt >= self.max_retries:
                    raise FotmobRateLimitError(
                        f"Fotmob rate-limited: {url} status={response.status_code}"
                    )
                time.sleep(wait)
                continue

            if response.status_code >= 400:
                raise FotmobError(
                    f"Fotmob request failed: {url} params={params} "
                    f"status={response.status_code}"
                )

            ctype = (response.headers.get("content-type") or "").lower()
            if "json" not in ctype:
                # Often an HTML block/challenge page when throttled.
                raise FotmobRateLimitError(
                    f"Fotmob returned non-JSON ({ctype or 'unknown'}) for {url}"
                )

            try:
                return response.json()
            except ValueError as exc:
                raise FotmobError(f"Fotmob returned invalid JSON for {url}") from exc

        raise FotmobError(f"Fotmob request failed after retries: {url}") from last_exc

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
        params: dict[str, Any] = {"id": league_id}
        if season:
            params["season"] = season
        return self._get("leagues", params)

    def get_match_details(self, match_id: int | str) -> dict[str, Any]:
        return self._get("matchDetails", {"matchId": match_id})

    def get_matches_by_date(self, date_yyyymmdd: str) -> dict[str, Any]:
        return self._get("matches", {"date": date_yyyymmdd})
