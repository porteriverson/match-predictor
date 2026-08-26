from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from match_predictor.match_details import load_prematch_snapshots, load_team_stats

FEATURE_COLUMNS = [
    # Table / form
    "home_position",
    "away_position",
    "home_ppg_home",
    "away_ppg_away",
    "points_diff",
    "gd_diff",
    "form_diff",
    # Lag-1 quality from prior finished match
    "home_lag_xg_diff",
    "away_lag_xg_diff",
    "home_lag_rating",
    "away_lag_rating",
    "home_lag_possession",
    "away_lag_possession",
    # Squad value (prematch XI when snapped, else lag)
    "market_value_diff",
    # Prematch availability snapshots (frozen while upcoming)
    "home_injuries",
    "away_injuries",
    "home_suspensions",
    "away_suspensions",
]

LAG_STAT_FIELDS = (
    "team_rating",
    "xg_for",
    "xg_against",
    "starter_market_value",
    "possession",
)


@dataclass
class TeamState:
    played: int = 0
    won: int = 0
    draw: int = 0
    lost: int = 0
    goals_for: int = 0
    goals_against: int = 0
    points: int = 0
    home_played: int = 0
    home_points: int = 0
    away_played: int = 0
    away_points: int = 0
    recent_points: list[int] = field(default_factory=list)

    @property
    def gd(self) -> int:
        return self.goals_for - self.goals_against

    @property
    def form(self) -> float:
        if not self.recent_points:
            return 0.0
        return sum(self.recent_points) / (3.0 * len(self.recent_points))

    @property
    def ppg_home(self) -> float:
        return self.home_points / self.home_played if self.home_played else 0.0

    @property
    def ppg_away(self) -> float:
        return self.away_points / self.away_played if self.away_played else 0.0

    def snapshot(self) -> dict[str, float | int]:
        return {
            "played": self.played,
            "won": self.won,
            "draw": self.draw,
            "lost": self.lost,
            "points": self.points,
            "goals_for": self.goals_for,
            "goals_against": self.goals_against,
            "gd": self.gd,
            "form": self.form,
            "ppg_home": self.ppg_home,
            "ppg_away": self.ppg_away,
        }

    def apply(self, goals_for: int, goals_against: int, *, home: bool) -> None:
        self.played += 1
        self.goals_for += goals_for
        self.goals_against += goals_against
        if goals_for > goals_against:
            self.won += 1
            pts = 3
        elif goals_for < goals_against:
            self.lost += 1
            pts = 0
        else:
            self.draw += 1
            pts = 1
        self.points += pts
        self.recent_points.append(pts)
        if len(self.recent_points) > 5:
            self.recent_points.pop(0)
        if home:
            self.home_played += 1
            self.home_points += pts
        else:
            self.away_played += 1
            self.away_points += pts


def _table_positions(states: dict[int, TeamState]) -> dict[int, int]:
    ordered = sorted(
        states.items(),
        key=lambda item: (item[1].points, item[1].gd, item[1].goals_for),
        reverse=True,
    )
    return {team_id: idx + 1 for idx, (team_id, _) in enumerate(ordered)}


def _feature_row(
    home_id: int,
    away_id: int,
    states: dict[int, TeamState],
    positions: dict[int, int],
) -> dict[str, float | int]:
    home = states[home_id].snapshot()
    away = states[away_id].snapshot()
    return {
        "home_position": positions.get(home_id, len(states) or 20),
        "away_position": positions.get(away_id, len(states) or 20),
        "home_ppg_home": home["ppg_home"],
        "away_ppg_away": away["ppg_away"],
        "points_diff": home["points"] - away["points"],
        "gd_diff": home["gd"] - away["gd"],
        "form_diff": home["form"] - away["form"],
        # Kept for training_matrix row filter (not in FEATURE_COLUMNS).
        "home_played": home["played"],
        "away_played": away["played"],
    }


def _empty_lag() -> dict[str, float]:
    return {field: 0.0 for field in LAG_STAT_FIELDS}


def _stats_lookup(team_stats: pd.DataFrame) -> dict[tuple[str, int], dict[str, float]]:
    if team_stats.empty:
        return {}
    lookup: dict[tuple[str, int], dict[str, float]] = {}
    for _, row in team_stats.iterrows():
        key = (str(row["match_id"]), int(row["team_id"]))
        lookup[key] = {
            field: float(row[field]) if pd.notna(row.get(field)) else 0.0
            for field in LAG_STAT_FIELDS
            if field in row.index
        }
        for field in LAG_STAT_FIELDS:
            lookup[key].setdefault(field, 0.0)
    return lookup


def _prematch_lookup(
    snapshots: pd.DataFrame,
) -> dict[tuple[str, int], dict[str, float]]:
    if snapshots.empty:
        return {}
    lookup: dict[tuple[str, int], dict[str, float]] = {}
    for _, row in snapshots.iterrows():
        key = (str(row["match_id"]), int(row["team_id"]))
        mv = row.get("xi_market_value")
        lookup[key] = {
            "injuries": float(row["injuries"]) if pd.notna(row.get("injuries")) else 0.0,
            "suspensions": (
                float(row["suspensions"]) if pd.notna(row.get("suspensions")) else 0.0
            ),
            "xi_market_value": float(mv) if pd.notna(mv) else 0.0,
            "has_xi_market_value": 1.0 if pd.notna(mv) and float(mv) > 0 else 0.0,
        }
    return lookup


def _side_detail_features(
    prefix: str,
    lag: dict[str, float],
    prematch: dict[str, float] | None,
) -> dict[str, float]:
    """Lag quality + frozen prematch availability / XI value for one side."""
    pre = prematch or {}
    xg_for = lag.get("xg_for") or 0.0
    xg_against = lag.get("xg_against") or 0.0
    lag_mv = lag.get("starter_market_value") or 0.0
    if pre.get("has_xi_market_value"):
        market_value = pre.get("xi_market_value") or 0.0
    else:
        market_value = lag_mv

    return {
        f"{prefix}_lag_xg_diff": xg_for - xg_against,
        f"{prefix}_lag_rating": lag.get("team_rating") or 0.0,
        f"{prefix}_lag_possession": lag.get("possession") or 0.0,
        f"{prefix}_market_value": market_value,
        f"{prefix}_injuries": pre.get("injuries") or 0.0,
        f"{prefix}_suspensions": pre.get("suspensions") or 0.0,
    }


def build_feature_frame(matches: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe pre-match features chronologically within each season."""
    if matches.empty:
        return matches.copy()

    working = matches.copy()
    working["home_goals"] = pd.to_numeric(working["home_goals"], errors="coerce")
    working["away_goals"] = pd.to_numeric(working["away_goals"], errors="coerce")
    working["matchweek"] = pd.to_numeric(working["matchweek"], errors="coerce")
    working = working.sort_values(
        by=["season", "matchweek", "date", "match_id"],
        kind="mergesort",
    )

    stats_lookup = _stats_lookup(load_team_stats())
    prematch_lookup = _prematch_lookup(load_prematch_snapshots())

    feature_rows: list[dict] = []
    for season, season_df in working.groupby("season", sort=False):
        states: dict[int, TeamState] = defaultdict(TeamState)
        last_finished_stats: dict[int, dict[str, float]] = {}

        for _, match in season_df.iterrows():
            home_id = int(match["home_team_id"])
            away_id = int(match["away_team_id"])
            match_id = str(match["match_id"])
            positions = _table_positions(states)
            feats = _feature_row(home_id, away_id, states, positions)

            home_lag = last_finished_stats.get(home_id) or _empty_lag()
            away_lag = last_finished_stats.get(away_id) or _empty_lag()
            home_pre = prematch_lookup.get((match_id, home_id))
            away_pre = prematch_lookup.get((match_id, away_id))

            home_detail = _side_detail_features("home", home_lag, home_pre)
            away_detail = _side_detail_features("away", away_lag, away_pre)
            feats.update(home_detail)
            feats.update(away_detail)
            feats["market_value_diff"] = (
                home_detail["home_market_value"] - away_detail["away_market_value"]
            )

            row = match.to_dict()
            row.update(feats)
            feature_rows.append(row)

            if match.get("status") == "finished" and pd.notna(match["home_goals"]):
                hg = int(match["home_goals"])
                ag = int(match["away_goals"])
                states[home_id].apply(hg, ag, home=True)
                states[away_id].apply(ag, hg, home=False)

                # Update lag memory AFTER emitting features (no leakage).
                home_stats = stats_lookup.get((match_id, home_id))
                away_stats = stats_lookup.get((match_id, away_id))
                if home_stats:
                    last_finished_stats[home_id] = home_stats
                if away_stats:
                    last_finished_stats[away_id] = away_stats

    return pd.DataFrame(feature_rows)


def training_matrix(featured: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    finished = featured[
        featured["status"].eq("finished")
        & featured["result"].isin(["H", "D", "A"])
        & (featured["home_played"] + featured["away_played"]).gt(0)
    ].copy()
    for col in FEATURE_COLUMNS:
        if col not in finished.columns:
            finished[col] = 0.0
    X = finished[FEATURE_COLUMNS].fillna(0.0)
    y = finished["result"]
    return X, y
