from __future__ import annotations

from functools import lru_cache

import pandas as pd

from match_predictor.paths import TEAMS_CSV


@lru_cache(maxsize=1)
def load_teams() -> pd.DataFrame:
    df = pd.read_csv(TEAMS_CSV)
    df["seed_id"] = df["seed_id"].astype(int)
    df["fotmob_id"] = df["fotmob_id"].astype(int)
    return df


def seed_id_to_team(seed_id: int) -> dict:
    teams = load_teams()
    row = teams.loc[teams["seed_id"] == int(seed_id)]
    if row.empty:
        raise KeyError(f"Unknown seed team id: {seed_id}")
    return row.iloc[0].to_dict()


def fotmob_id_to_team(fotmob_id: int) -> dict | None:
    teams = load_teams()
    row = teams.loc[teams["fotmob_id"] == int(fotmob_id)]
    if row.empty:
        return None
    return row.iloc[0].to_dict()


def upsert_fotmob_team(fotmob_id: int, name: str, short_name: str | None = None) -> None:
    """Ensure a Fotmob-only team (e. and.g. newly promoted) exists in teams.csv."""
    teams = load_teams()
    if (teams["fotmob_id"] == int(fotmob_id)).any():
        return
    new_row = {
        "seed_id": -int(fotmob_id),
        "name": name,
        "short_name": short_name or name,
        "fotmob_id": int(fotmob_id),
    }
    updated = pd.concat([teams, pd.DataFrame([new_row])], ignore_index=True)
    updated.to_csv(TEAMS_CSV, index=False)
    load_teams.cache_clear()
