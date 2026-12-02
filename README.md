# Premier League Match Predictor

Local CLI that syncs Premier League results from Fotmob, merges them with historical seed data, and predicts the next matchweek with a reproducible scikit-learn model.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Weekly workflow

```bash
python -m match_predictor run-weekly
```

Or step by step:

```bash
python -m match_predictor probe       # cache sample Fotmob JSON under data/raw/fotmob/
python -m match_predictor bootstrap   # seed CSVs + Fotmob history → data/matches.parquet
python -m match_predictor sync        # refresh current season + light enrich
python -m match_predictor enrich --cache-only   # parse already-downloaded match JSON (no API)
python -m match_predictor enrich --limit 50     # slow backfill; default 1.5s between fetches
python -m match_predictor train       # fit model → models/latest.joblib
python -m match_predictor predict     # next MW → data/predictions/
```

## Data

- Seed history: `data/raw/raw_PL_data.csv` (2023/24–2024/25 era fixtures)
- Team map: `data/teams.csv` (football-data.org seed IDs ↔ Fotmob IDs)
- Canonical store: `data/matches.parquet`
- Match detail aggregates: `data/match_team_stats.parquet` (xG, ratings, possession, lag market value)
- Prematch snapshots: `data/prematch_snapshots.parquet` (injuries / suspensions / predicted XI value, frozen while upcoming)
- Cached match JSON: `data/raw/fotmob/matches/{id}.json`
- Predictions: `data/predictions/*.csv`

### Features (slim set)

Pre-match standings/form diffs, lag-1 Fotmob quality (xG diff, rating, possession), market-value diff, and frozen injury/suspension counts.

Availability is **snapshotted while the fixture is still upcoming** (`predicted` / `lastStarting11` lineups). After kickoff, finished match payloads overwrite `match_team_stats` but do **not** clobber `prematch_snapshots`, so those counts remain usable for future training.

The model predicts `H` / `D` / `A` with class probabilities.

## Notes

League fixtures and match details are fetched from FotMob’s public web pages and their embedded `__NEXT_DATA__` JSON. League pages provide season fixtures and each fixture’s match page URL; match pages provide stats, lineups, and availability. Upcoming match pages are refreshed each run so prematch snapshots stay current. The extracted page props are cached under `data/raw/fotmob/`.

Be gentle with FotMob’s pages:
- `sync` / `run-weekly` only do a **light** enrich (cache harvest + upcoming MW + ~20 recent finished).
- Full history backfill is opt-in via `enrich`, defaults to **1.5s** between network calls, stops on rate limit, and resumes from cache next time.
- Prefer `enrich --cache-only` after a partial download to rebuild `match_team_stats.parquet` with zero API traffic.
