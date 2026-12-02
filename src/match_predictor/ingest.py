from __future__ import annotations

import re
from typing import Any

import pandas as pd

from match_predictor.fotmob_client import FotmobClient
from match_predictor.paths import MATCHES_PARQUET, PL_LEAGUE_ID, SEED_RAW_CSV, ensure_dirs
from match_predictor.teams import fotmob_id_to_team, seed_id_to_team, upsert_fotmob_team

CANONICAL_COLUMNS = [
    "match_id",
    "season",
    "matchweek",
    "date",
    "home_team_id",
    "away_team_id",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
    "source",
    "status",
    "page_url",
]


def _result_from_goals(home_goals: int | None, away_goals: int | None) -> str | None:
    if home_goals is None or away_goals is None:
        return None
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def _normalize_season(season: str | int | float) -> str:
    """Convert 2023, 2023.0, or 2023/2024 to canonical 2023/2024."""
    if pd.isna(season):
        return ""
    text = str(season).strip()
    if re.fullmatch(r"\d{4}(?:\.0+)?", text):
        year = int(float(text))
        return f"{year}/{year + 1}"
    return text.replace("-", "/")


def _parse_score_str(score_str: str | None) -> tuple[int | None, int | None]:
    if not score_str:
        return None, None
    match = re.search(r"(\d+)\s*[-–]\s*(\d+)", score_str)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def load_seed_matches(path=SEED_RAW_CSV) -> pd.DataFrame:
    raw = pd.read_csv(path)
    rows: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        home = seed_id_to_team(int(row["homeTeam.id"]))
        away = seed_id_to_team(int(row["awayTeam.id"]))
        home_goals = int(row["score.fullTime.home"])
        away_goals = int(row["score.fullTime.away"])
        # Seed winner encoding: 0=away, 1=draw, 2=home (football-data style varies);
        # prefer goals for result.
        rows.append(
            {
                "match_id": f"seed-{int(row['id'])}",
                "season": _normalize_season(row["season"]),
                "matchweek": int(row["matchday"]),
                "date": pd.NaT,
                "home_team_id": int(home["fotmob_id"]),
                "away_team_id": int(away["fotmob_id"]),
                "home_team": home["name"],
                "away_team": away["name"],
                "home_goals": home_goals,
                "away_goals": away_goals,
                "result": _result_from_goals(home_goals, away_goals),
                "source": "seed",
                "status": "finished",
                "page_url": None,
            }
        )
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)


def _fotmob_match_to_row(match: dict[str, Any], season: str) -> dict[str, Any]:
    home = match["home"]
    away = match["away"]
    home_id = int(home["id"])
    away_id = int(away["id"])
    upsert_fotmob_team(home_id, home["name"], home.get("shortName"))
    upsert_fotmob_team(away_id, away["name"], away.get("shortName"))

    home_team = fotmob_id_to_team(home_id)
    away_team = fotmob_id_to_team(away_id)
    status = match.get("status") or {}
    finished = bool(status.get("finished"))
    started = bool(status.get("started"))
    home_goals, away_goals = _parse_score_str(status.get("scoreStr"))

    if finished:
        match_status = "finished"
    elif started:
        match_status = "live"
    else:
        match_status = "scheduled"

    round_name = match.get("roundName")
    try:
        matchweek = int(round_name)
    except (TypeError, ValueError):
        try:
            matchweek = int(match.get("round"))
        except (TypeError, ValueError):
            matchweek = None

    return {
        "match_id": f"fotmob-{match['id']}",
        "season": _normalize_season(season),
        "matchweek": matchweek,
        "date": pd.to_datetime(status.get("utcTime"), utc=True, errors="coerce"),
        "home_team_id": home_id,
        "away_team_id": away_id,
        "home_team": (home_team or {}).get("name") or home["name"],
        "away_team": (away_team or {}).get("name") or away["name"],
        "home_goals": home_goals,
        "away_goals": away_goals,
        "result": _result_from_goals(home_goals, away_goals) if finished else None,
        "source": "fotmob",
        "status": match_status,
        "page_url": match.get("pageUrl"),
    }


def fetch_fotmob_season(
    client: FotmobClient | None = None,
    season: str | None = None,
    league_id: int = PL_LEAGUE_ID,
) -> pd.DataFrame:
    client = client or FotmobClient()
    payload = client.get_league(league_id, season=season)
    return _fotmob_league_payload_to_frame(payload, season=season)


def _fotmob_league_payload_to_frame(
    payload: dict[str, Any],
    *,
    season: str | None = None,
) -> pd.DataFrame:
    selected = season or (
        (payload.get("details") or {}).get("selectedSeason")
        or ((payload.get("overview") or {}).get("selectedSeason"))
    )
    matches = (payload.get("fixtures") or {}).get("allMatches") or []
    rows = [_fotmob_match_to_row(m, str(selected)) for m in matches]
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)


def load_matches() -> pd.DataFrame:
    ensure_dirs()
    if not MATCHES_PARQUET.exists():
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    df = pd.read_parquet(MATCHES_PARQUET)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    return df


def save_matches(df: pd.DataFrame) -> None:
    ensure_dirs()
    out = df.copy()
    for col in CANONICAL_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[CANONICAL_COLUMNS].sort_values(
        by=["season", "matchweek", "date", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    out.to_parquet(MATCHES_PARQUET, index=False)


def _dedupe_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Prefer fotmob rows over seed when the same fixture appears twice."""
    if df.empty:
        return df

    working = df.copy()
    working["home_goals"] = pd.to_numeric(working["home_goals"], errors="coerce")
    working["away_goals"] = pd.to_numeric(working["away_goals"], errors="coerce")
    working["matchweek"] = pd.to_numeric(working["matchweek"], errors="coerce")

    # Exact ID dedupe first (fotmob updates overwrite older fotmob rows).
    working = working.drop_duplicates(subset=["match_id"], keep="last")

    # Cross-source fixture key: season + teams + score for finished games.
    finished = working["status"].eq("finished") & working["home_goals"].notna()
    key_cols = ["season", "home_team_id", "away_team_id", "home_goals", "away_goals"]
    working["_priority"] = working["source"].map({"fotmob": 1, "seed": 0}).fillna(0)
    finished_rows = working.loc[finished].sort_values("_priority")
    finished_rows = finished_rows.drop_duplicates(subset=key_cols, keep="last")
    other_rows = working.loc[~finished]
    combined = pd.concat([finished_rows, other_rows], ignore_index=True)
    return combined.drop(columns=["_priority"], errors="ignore")


def available_seasons(client: FotmobClient | None = None) -> list[str]:
    client = client or FotmobClient()
    payload = client.get_league(PL_LEAGUE_ID)
    seasons = list(payload.get("allAvailableSeasons") or [])
    current = (
        (payload.get("details") or {}).get("selectedSeason")
        or ((payload.get("overview") or {}).get("selectedSeason"))
    )
    if current and current not in seasons:
        seasons.insert(0, str(current))
    return [str(s) for s in seasons]


def default_bootstrap_seasons(client: FotmobClient | None = None) -> list[str]:
    """Seed-overlap seasons plus the current Fotmob season."""
    client = client or FotmobClient()
    seasons = available_seasons(client)
    wanted = {"2023/2024", "2024/2025", "2025/2026"}
    current = seasons[0] if seasons else None
    selected = [s for s in seasons if s in wanted]
    # Prefer chronological order for stability.
    selected = sorted(selected)
    if current and current not in selected:
        selected.append(current)
    if not selected:
        selected = ["2023/2024", "2024/2025", "2025/2026"]
        if current:
            selected.append(current)
    return selected


def bootstrap_from_seed_and_fotmob(
    seasons: list[str] | None = None,
    client: FotmobClient | None = None,
) -> pd.DataFrame:
    """Load seed history and overlay Fotmob seasons for dates + ongoing coverage."""
    client = client or FotmobClient()
    seasons = seasons or default_bootstrap_seasons(client)
    frames = [load_seed_matches()]
    for season in seasons:
        payload = client.get_league(PL_LEAGUE_ID, season=season)
        frames.append(_fotmob_league_payload_to_frame(payload, season=season))
        client.save_json(
            f"league_47_{season.replace('/', '-')}.json",
            payload,
        )
    combined = _dedupe_matches(pd.concat(frames, ignore_index=True))
    save_matches(combined)
    return combined


def sync_current_season(client: FotmobClient | None = None) -> pd.DataFrame:
    """Pull the current PL season from Fotmob and upsert into local history."""
    client = client or FotmobClient()
    existing = load_matches()
    payload = client.get_league(PL_LEAGUE_ID)
    current = _fotmob_league_payload_to_frame(payload)
    season = current["season"].dropna().iloc[0] if not current.empty else None
    if season:
        client.save_json(
            f"league_47_{str(season).replace('/', '-')}_latest.json",
            payload,
        )
    combined = _dedupe_matches(pd.concat([existing, current], ignore_index=True))
    save_matches(combined)
    return combined


def get_upcoming_matchweek(df: pd.DataFrame | None = None) -> pd.DataFrame:
    matches = load_matches() if df is None else df
    scheduled = matches[matches["status"].eq("scheduled")].copy()
    if scheduled.empty:
        return scheduled
    # Prefer the earliest unfinished matchweek in the latest season.
    latest_season = scheduled["season"].max()
    season_games = scheduled[scheduled["season"].eq(latest_season)]
    next_mw = season_games["matchweek"].min()
    return season_games[season_games["matchweek"].eq(next_mw)].sort_values(
        by=["date", "match_id"]
    )
