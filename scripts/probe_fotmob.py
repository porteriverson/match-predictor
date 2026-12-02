#!/usr/bin/env python3
"""Fetch and cache sample Fotmob Premier League payloads."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from match_predictor.fotmob_client import FotmobClient  # noqa: E402
from match_predictor.paths import PL_LEAGUE_ID  # noqa: E402


def _pick_match(matches: list[dict], finished: bool) -> dict | None:
    for match in matches:
        status = (match.get("status") or {})
        finished_flag = bool(status.get("finished"))
        started_flag = bool(status.get("started"))
        if finished and finished_flag:
            return match
        if not finished and not started_flag and not finished_flag:
            return match
    return None


def main() -> None:
    client = FotmobClient()
    league = client.get_league(PL_LEAGUE_ID)
    league_path = client.save_json("league_47_overview.json", league)
    print(f"saved {league_path}")

    all_matches = (league.get("fixtures") or {}).get("allMatches") or []
    if not all_matches:
        all_matches = (
            ((league.get("overview") or {}).get("matches") or {}).get("allMatches")
            or []
        )
    finished = _pick_match(all_matches, finished=True)
    upcoming = _pick_match(all_matches, finished=False)

    if finished:
        match_id = finished.get("id")
        details = client.get_match_data(match_id, page_url=finished.get("pageUrl"))
        path = client.save_json(f"match_{match_id}_finished.json", details)
        print(f"saved finished match {match_id} -> {path}")
    else:
        print("no finished match found in current league payload")

    if upcoming:
        match_id = upcoming.get("id")
        details = client.get_match_data(match_id, page_url=upcoming.get("pageUrl"))
        path = client.save_json(f"match_{match_id}_upcoming.json", details)
        print(f"saved upcoming match {match_id} -> {path}")
    else:
        print("no upcoming match found in current league payload")

    # Also cache a historical season for seed alignment.
    for season in ("2023/2024", "2024/2025"):
        historical = client.get_league(PL_LEAGUE_ID, season=season)
        path = client.save_json(
            f"league_47_{season.replace('/', '-')}.json", historical
        )
        n = len((historical.get("fixtures") or {}).get("allMatches") or [])
        print(f"saved {season}: {n} matches -> {path}")


if __name__ == "__main__":
    main()
