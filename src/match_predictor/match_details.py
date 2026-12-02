from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from match_predictor.fotmob_client import FotmobClient, FotmobError, FotmobRateLimitError
from match_predictor.ingest import get_upcoming_matchweek, load_matches
from match_predictor.paths import (
    FOTMOB_MATCHES_CACHE_DIR,
    FOTMOB_RAW_DIR,
    MATCH_TEAM_STATS_PARQUET,
    PREMATCH_SNAPSHOTS_PARQUET,
    ensure_dirs,
)

# Default pacing: prefer cache; when fetching, wait ~1.5s between calls.
DEFAULT_SLEEP_S = 1.5
UPSERT_EVERY = 25

# Lineup types that represent a pre-kickoff view (safe to freeze for training).
PREMATCH_LINEUP_TYPES = frozenset({"predicted", "lastStarting11", "unavailable"})

TEAM_STAT_COLUMNS = [
    "match_id",
    "fotmob_match_id",
    "team_id",
    "is_home",
    "lineup_type",
    "avg_starter_age",
    "starter_market_value",
    "team_rating",
    "distance_starters_sum",
    "distance_team",
    "top_speed_avg",
    "unavailable_injuries",
    "unavailable_suspensions",
    "unavailable_total",
    "xg_for",
    "xg_against",
    "possession",
    "shots",
    "shots_on_target",
]

PREMATCH_SNAPSHOT_COLUMNS = [
    "match_id",
    "team_id",
    "is_home",
    "injuries",
    "suspensions",
    "xi_age",
    "xi_market_value",
    "lineup_type",
    "snapped_at",
]


def fotmob_id_from_match_id(match_id: str | int) -> str | None:
    text = str(match_id)
    if text.startswith("fotmob-"):
        return text.removeprefix("fotmob-")
    if re.fullmatch(r"\d+", text):
        return text
    return None


def cache_path_for(fotmob_match_id: str | int) -> Path:
    return FOTMOB_MATCHES_CACHE_DIR / f"{fotmob_match_id}.json"


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    # Values like "565 (92%)" or "1.88"
    match = re.match(r"^([+-]?\d+(?:\.\d+)?)", text.replace(",", ""))
    if not match:
        return None
    return float(match.group(1))


def _stat_pair_map(payload: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Map Fotmob stat keys -> (home_value, away_value) from All-period stats."""
    content = payload.get("content") or {}
    stats = content.get("stats") or {}
    periods = stats.get("Periods") or {}
    all_period = periods.get("All") or {}
    blocks = all_period.get("stats") or []
    out: dict[str, tuple[Any, Any]] = {}
    for block in blocks:
        for item in block.get("stats") or []:
            key = item.get("key")
            values = item.get("stats")
            if not key or not isinstance(values, list) or len(values) < 2:
                continue
            # Prefer first non-null pair if key repeats (headers then values).
            if key in out and out[key][0] is None and out[key][1] is None:
                out[key] = (values[0], values[1])
            elif key not in out:
                out[key] = (values[0], values[1])
            elif values[0] is not None or values[1] is not None:
                out[key] = (values[0], values[1])
    return out


def _unavailable_counts(team: dict[str, Any]) -> tuple[int, int, int]:
    injuries = 0
    suspensions = 0
    for player in team.get("unavailable") or []:
        info = player.get("unavailability") or {}
        kind = str(info.get("type") or "").lower()
        if kind == "injury":
            injuries += 1
        elif kind == "suspension":
            suspensions += 1
    total = len(team.get("unavailable") or [])
    return injuries, suspensions, total


def _starter_physical(team: dict[str, Any]) -> tuple[float | None, float | None]:
    distances: list[float] = []
    speeds: list[float] = []
    for player in team.get("starters") or []:
        perf = player.get("performance") or {}
        dist = _to_float(perf.get("totalDistanceCovered"))
        speed = _to_float(perf.get("topSpeed"))
        if dist is not None:
            distances.append(dist)
        if speed is not None:
            speeds.append(speed)
    dist_sum = sum(distances) if distances else None
    speed_avg = (sum(speeds) / len(speeds)) if speeds else None
    return dist_sum, speed_avg


def parse_match_details(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract one row per team from a FotMob match-page payload."""
    general = payload.get("general") or {}
    content = payload.get("content") or {}
    lineup = content.get("lineup") or {}
    fotmob_match_id = str(
        general.get("matchId")
        or lineup.get("matchId")
        or (payload.get("header") or {}).get("matchId")
        or ""
    )
    if not fotmob_match_id:
        return []

    match_id = f"fotmob-{fotmob_match_id}"
    lineup_type = lineup.get("lineupType")
    stat_map = _stat_pair_map(payload)

    def side_row(team: dict[str, Any], *, is_home: bool) -> dict[str, Any]:
        idx = 0 if is_home else 1
        opp = 1 - idx
        injuries, suspensions, unavailable_total = _unavailable_counts(team)
        dist_starters, top_speed_avg = _starter_physical(team)
        xg_pair = stat_map.get("expected_goals")
        poss_pair = stat_map.get("BallPossesion")
        shots_pair = stat_map.get("total_shots")
        sot_pair = stat_map.get("ShotsOnTarget")
        dist_team_pair = stat_map.get("physical_metrics_distance_covered")

        xg_for = _to_float(xg_pair[idx]) if xg_pair else None
        xg_against = _to_float(xg_pair[opp]) if xg_pair else None

        return {
            "match_id": match_id,
            "fotmob_match_id": fotmob_match_id,
            "team_id": int(team["id"]),
            "is_home": bool(is_home),
            "lineup_type": lineup_type,
            "avg_starter_age": _to_float(team.get("averageStarterAge")),
            "starter_market_value": _to_float(team.get("totalStarterMarketValue")),
            "team_rating": _to_float(team.get("rating")),
            "distance_starters_sum": dist_starters,
            "distance_team": (
                _to_float(dist_team_pair[idx]) if dist_team_pair else dist_starters
            ),
            "top_speed_avg": top_speed_avg,
            "unavailable_injuries": injuries,
            "unavailable_suspensions": suspensions,
            "unavailable_total": unavailable_total,
            "xg_for": xg_for,
            "xg_against": xg_against,
            "possession": _to_float(poss_pair[idx]) if poss_pair else None,
            "shots": _to_float(shots_pair[idx]) if shots_pair else None,
            "shots_on_target": _to_float(sot_pair[idx]) if sot_pair else None,
        }

    rows: list[dict[str, Any]] = []
    home = lineup.get("homeTeam")
    away = lineup.get("awayTeam")
    if home:
        rows.append(side_row(home, is_home=True))
    if away:
        rows.append(side_row(away, is_home=False))
    return rows


def load_team_stats() -> pd.DataFrame:
    ensure_dirs()
    if not MATCH_TEAM_STATS_PARQUET.exists():
        return pd.DataFrame(columns=TEAM_STAT_COLUMNS)
    return pd.read_parquet(MATCH_TEAM_STATS_PARQUET)


def save_team_stats(df: pd.DataFrame) -> None:
    ensure_dirs()
    out = df.copy()
    for col in TEAM_STAT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[TEAM_STAT_COLUMNS]
    out = out.drop_duplicates(subset=["match_id", "team_id"], keep="last")
    out = out.sort_values(["match_id", "team_id"]).reset_index(drop=True)
    out.to_parquet(MATCH_TEAM_STATS_PARQUET, index=False)


def upsert_team_stats(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    new_df = pd.DataFrame(list(rows))
    if new_df.empty:
        return load_team_stats()
    existing = load_team_stats()
    combined = pd.concat([existing, new_df], ignore_index=True)
    save_team_stats(combined)
    return load_team_stats()


def load_prematch_snapshots() -> pd.DataFrame:
    ensure_dirs()
    if not PREMATCH_SNAPSHOTS_PARQUET.exists():
        return pd.DataFrame(columns=PREMATCH_SNAPSHOT_COLUMNS)
    return pd.read_parquet(PREMATCH_SNAPSHOTS_PARQUET)


def save_prematch_snapshots(df: pd.DataFrame) -> None:
    ensure_dirs()
    out = df.copy()
    for col in PREMATCH_SNAPSHOT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[PREMATCH_SNAPSHOT_COLUMNS]
    out = out.drop_duplicates(subset=["match_id", "team_id"], keep="last")
    out = out.sort_values(["match_id", "team_id"]).reset_index(drop=True)
    out.to_parquet(PREMATCH_SNAPSHOTS_PARQUET, index=False)


def _team_stat_rows_to_prematch(
    rows: Iterable[dict[str, Any]],
    *,
    snapped_at: str | None = None,
) -> list[dict[str, Any]]:
    """Convert parsed team-stat rows into freezeable prematch snapshots."""
    stamp = snapped_at or pd.Timestamp.now(tz="UTC").isoformat()
    out: list[dict[str, Any]] = []
    for row in rows:
        lineup_type = str(row.get("lineup_type") or "")
        if lineup_type not in PREMATCH_LINEUP_TYPES:
            continue
        out.append(
            {
                "match_id": str(row["match_id"]),
                "team_id": int(row["team_id"]),
                "is_home": bool(row.get("is_home")),
                "injuries": int(row.get("unavailable_injuries") or 0),
                "suspensions": int(row.get("unavailable_suspensions") or 0),
                "xi_age": row.get("avg_starter_age"),
                "xi_market_value": row.get("starter_market_value"),
                "lineup_type": lineup_type,
                "snapped_at": stamp,
            }
        )
    return out


def upsert_prematch_snapshots(
    rows: Iterable[dict[str, Any]],
    *,
    refresh_match_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Persist prematch XI / availability. Never overwrite with finished-game data.

    Rows whose match_id is in refresh_match_ids (typically the upcoming MW)
    replace existing snapshots so injury lists stay current until kickoff.
    All other keys are insert-only.
    """
    new_rows = _team_stat_rows_to_prematch(rows)
    if not new_rows:
        return load_prematch_snapshots()

    refresh_ids = refresh_match_ids or set()
    existing = load_prematch_snapshots()
    new_df = pd.DataFrame(new_rows)
    if existing.empty:
        save_prematch_snapshots(new_df)
        return load_prematch_snapshots()

    existing_keys = {
        (str(mid), int(tid)): idx
        for idx, (mid, tid) in enumerate(
            zip(existing["match_id"].astype(str), existing["team_id"].astype(int))
        )
    }
    keep_mask = [True] * len(existing)
    to_add: list[dict[str, Any]] = []
    for row in new_rows:
        key = (str(row["match_id"]), int(row["team_id"]))
        if key in existing_keys:
            if key[0] in refresh_ids:
                keep_mask[existing_keys[key]] = False
                to_add.append(row)
            # else: frozen — keep prior snapshot
        else:
            to_add.append(row)

    if not to_add and all(keep_mask):
        return existing

    kept = existing.loc[keep_mask]
    combined = pd.concat([kept, pd.DataFrame(to_add)], ignore_index=True)
    save_prematch_snapshots(combined)
    return load_prematch_snapshots()


def seed_prematch_from_team_stats(
    *,
    refresh_match_ids: set[str] | None = None,
) -> int:
    """Backfill snapshots from any prematch lineup rows already in team stats."""
    stats = load_team_stats()
    if stats.empty:
        return 0
    pre = stats[stats["lineup_type"].isin(PREMATCH_LINEUP_TYPES)]
    if pre.empty:
        return 0
    before = len(load_prematch_snapshots())
    upsert_prematch_snapshots(
        pre.to_dict(orient="records"),
        refresh_match_ids=refresh_match_ids,
    )
    after = len(load_prematch_snapshots())
    return max(0, after - before)


def load_cached_details(fotmob_match_id: str | int) -> dict[str, Any] | None:
    path = cache_path_for(fotmob_match_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _cached_match_page_urls() -> dict[str, str]:
    """Recover page URLs from previously cached league payloads."""
    urls: dict[str, str] = {}
    for path in FOTMOB_RAW_DIR.glob("league_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        fixtures = payload.get("fixtures") or {}
        matches = fixtures.get("allMatches") or []
        if not matches:
            matches = (
                ((payload.get("overview") or {}).get("matches") or {}).get(
                    "allMatches"
                )
                or []
            )
        for match in matches:
            match_id = match.get("id")
            page_url = match.get("pageUrl")
            if match_id is not None and isinstance(page_url, str) and page_url:
                urls[str(match_id)] = page_url
    return urls


def fetch_and_cache_details(
    fotmob_match_id: str | int,
    client: FotmobClient | None = None,
    *,
    page_url: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    ensure_dirs()
    client = client or FotmobClient()
    path = cache_path_for(fotmob_match_id)
    if path.exists() and not force:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "content" in payload:
            return payload
        path.unlink(missing_ok=True)
    payload = client.get_match_data(fotmob_match_id, page_url=page_url)
    if not isinstance(payload, dict) or "content" not in payload:
        raise FotmobError(f"Unexpected match-page payload for {fotmob_match_id}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def enrich_match_details(
    *,
    finished_only: bool = True,
    include_upcoming: bool = False,
    force: bool = False,
    sleep_s: float = DEFAULT_SLEEP_S,
    limit: int | None = None,
    network: bool = True,
    client: FotmobClient | None = None,
) -> dict[str, int]:
    """Fetch/parse match-page data for matches missing from the stats store.

    Prefers local cache. Network fetches are paced and stop on rate limits.
    Prematch lineup/availability rows are frozen into prematch_snapshots.parquet
    so they survive after the fixture finishes and team_stats are overwritten.
    """
    client = client or FotmobClient()
    matches = load_matches()
    if matches.empty:
        return {
            "fetched": 0,
            "parsed": 0,
            "skipped": 0,
            "failed": 0,
            "targets": 0,
            "stopped_rate_limit": 0,
            "cache_parsed": 0,
            "prematch_rows": 0,
        }

    cache_summary = enrich_from_cache_only()

    existing = load_team_stats()
    have_ids = set(existing["match_id"].astype(str)) if not existing.empty else set()

    candidates = matches.copy()
    if include_upcoming and not finished_only:
        candidates = get_upcoming_matchweek(matches)
    elif finished_only and include_upcoming:
        upcoming = get_upcoming_matchweek(matches)
        finished = candidates[candidates["status"].eq("finished")]
        candidates = pd.concat([finished, upcoming], ignore_index=True)
    elif finished_only:
        candidates = candidates[candidates["status"].eq("finished")]

    candidates = candidates[candidates["source"].eq("fotmob")]
    candidates = candidates.drop_duplicates(subset=["match_id"])

    upcoming_ids: set[str] = set()
    if include_upcoming:
        upcoming_ids = set(get_upcoming_matchweek(matches)["match_id"].astype(str))

    to_process: list[tuple[str, str, str | None]] = []
    cached_page_urls = _cached_match_page_urls()
    for _, row in candidates.iterrows():
        match_id = str(row["match_id"])
        fid = fotmob_id_from_match_id(match_id)
        if not fid:
            continue
        if match_id in have_ids and match_id not in upcoming_ids and not force:
            continue
        page_url = row.get("page_url")
        if not isinstance(page_url, str) or not page_url:
            page_url = cached_page_urls.get(fid)
        to_process.append((match_id, fid, page_url))

    if limit is not None:
        to_process = to_process[:limit]

    fetched = 0
    parsed = 0
    skipped = 0
    failed = 0
    stopped_rate_limit = 0
    prematch_touched = 0
    new_rows: list[dict[str, Any]] = []

    def _flush() -> None:
        nonlocal new_rows, prematch_touched
        if not new_rows:
            return
        upsert_team_stats(new_rows)
        pre_count = len(_team_stat_rows_to_prematch(new_rows))
        if pre_count:
            upsert_prematch_snapshots(new_rows, refresh_match_ids=upcoming_ids)
            prematch_touched += pre_count
        new_rows = []

    for match_id, fid, page_url in to_process:
        path = cache_path_for(fid)
        refresh_upcoming = match_id in upcoming_ids
        force_fetch = force or refresh_upcoming
        had_cache = path.exists() and not force_fetch
        if not had_cache and not network:
            skipped += 1
            continue
        try:
            payload = fetch_and_cache_details(
                fid,
                client=client,
                page_url=page_url,
                force=force_fetch,
            )
            if not had_cache:
                fetched += 1
                if sleep_s > 0:
                    time.sleep(sleep_s)
            rows = parse_match_details(payload)
            if not rows:
                skipped += 1
                continue
            new_rows.extend(rows)
            parsed += 1
            if len(new_rows) >= UPSERT_EVERY * 2:
                _flush()
        except FotmobRateLimitError:
            failed += 1
            stopped_rate_limit = 1
            _flush()
            break
        except (FotmobError, OSError, ValueError, KeyError, TypeError):
            failed += 1

    _flush()

    return {
        "fetched": fetched,
        "parsed": parsed,
        "skipped": skipped,
        "failed": failed,
        "targets": len(to_process),
        "stopped_rate_limit": stopped_rate_limit,
        "cache_parsed": cache_summary.get("parsed", 0),
        "prematch_rows": prematch_touched + int(cache_summary.get("prematch_rows", 0)),
    }


def enrich_recent_and_upcoming(
    *,
    sleep_s: float = DEFAULT_SLEEP_S,
    recent_finished_limit: int = 20,
    client: FotmobClient | None = None,
) -> dict[str, int]:
    """Weekly enrich: harvest cache, refresh upcoming XI, fetch a small recent batch."""
    client = client or FotmobClient()
    cache_summary = enrich_from_cache_only()

    upcoming_summary = enrich_match_details(
        finished_only=False,
        include_upcoming=True,
        sleep_s=sleep_s,
        network=True,
        client=client,
    )

    recent_summary = enrich_match_details(
        finished_only=True,
        include_upcoming=False,
        sleep_s=sleep_s,
        limit=recent_finished_limit,
        network=True,
        client=client,
    )

    return {
        "cache_parsed": cache_summary.get("parsed", 0),
        "upcoming_fetched": upcoming_summary.get("fetched", 0),
        "upcoming_parsed": upcoming_summary.get("parsed", 0),
        "recent_fetched": recent_summary.get("fetched", 0),
        "recent_parsed": recent_summary.get("parsed", 0),
        "prematch_rows": int(upcoming_summary.get("prematch_rows", 0))
        + int(cache_summary.get("prematch_rows", 0)),
        "stopped_rate_limit": max(
            int(upcoming_summary.get("stopped_rate_limit", 0)),
            int(recent_summary.get("stopped_rate_limit", 0)),
        ),
    }


def enrich_from_cache_only() -> dict[str, int]:
    """Parse any cached match JSON files into the stats store (no network)."""
    ensure_dirs()
    new_rows: list[dict[str, Any]] = []
    parsed = 0
    failed = 0
    for path in sorted(FOTMOB_MATCHES_CACHE_DIR.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or "content" not in payload:
                failed += 1
                continue
            rows = parse_match_details(payload)
            if rows:
                new_rows.extend(rows)
                parsed += 1
        except (OSError, ValueError, KeyError, TypeError):
            failed += 1
    for path in (FOTMOB_MATCHES_CACHE_DIR.parent).glob("match_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or "content" not in payload:
                failed += 1
                continue
            rows = parse_match_details(payload)
            if rows:
                new_rows.extend(rows)
                parsed += 1
        except (OSError, ValueError, KeyError, TypeError):
            failed += 1
    prematch_rows = 0
    if new_rows:
        upsert_team_stats(new_rows)
        # Only fill gaps from cache — do not clobber fresher upcoming snaps.
        before = len(load_prematch_snapshots())
        upsert_prematch_snapshots(new_rows, refresh_match_ids=set())
        prematch_rows = max(0, len(load_prematch_snapshots()) - before)
    seeded = seed_prematch_from_team_stats()
    return {
        "parsed": parsed,
        "failed": failed,
        "rows": len(new_rows),
        "prematch_rows": prematch_rows + seeded,
    }
