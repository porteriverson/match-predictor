from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FOTMOB_RAW_DIR = RAW_DIR / "fotmob"
PREDICTIONS_DIR = DATA_DIR / "predictions"
MODELS_DIR = ROOT / "models"
SEED_RAW_CSV = RAW_DIR / "raw_PL_data.csv"
TEAMS_CSV = DATA_DIR / "teams.csv"
MATCHES_PARQUET = DATA_DIR / "matches.parquet"
MATCH_TEAM_STATS_PARQUET = DATA_DIR / "match_team_stats.parquet"
PREMATCH_SNAPSHOTS_PARQUET = DATA_DIR / "prematch_snapshots.parquet"
FOTMOB_MATCHES_CACHE_DIR = FOTMOB_RAW_DIR / "matches"
MODEL_PATH = MODELS_DIR / "latest.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

PL_LEAGUE_ID = 47
RANDOM_STATE = 42


def ensure_dirs() -> None:
    for path in (
        RAW_DIR,
        FOTMOB_RAW_DIR,
        FOTMOB_MATCHES_CACHE_DIR,
        PREDICTIONS_DIR,
        MODELS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
