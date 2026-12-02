from __future__ import annotations

import json
from typing import Optional

import typer

from match_predictor.fotmob_client import FotmobClient
from match_predictor.ingest import (
    bootstrap_from_seed_and_fotmob,
    get_upcoming_matchweek,
    load_matches,
    sync_current_season,
)
from match_predictor.model import (
    format_feature_importance_lines,
    format_prediction_lines,
    predict_upcoming,
    train_model,
)
from match_predictor.paths import METRICS_PATH, MATCHES_PARQUET, PL_LEAGUE_ID, ensure_dirs


def _load_feature_importance() -> list[dict] | None:
    if not METRICS_PATH.exists():
        return None
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    ranking = metrics.get("feature_importance")
    return ranking if isinstance(ranking, list) and ranking else None


def _print_feature_importance() -> None:
    ranking = _load_feature_importance()
    if not ranking:
        return
    for line in format_feature_importance_lines(ranking):
        typer.echo(line)
    typer.echo("")


def _load_accuracy_summary() -> str | None:
    if not METRICS_PATH.exists():
        return None
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    acc = metrics.get("accuracy_mean")
    if acc is None:
        return None
    n_folds = metrics.get("n_folds")
    lift = metrics.get("lift_vs_majority_mean")
    parts = [f"model accuracy (walk-forward): {float(acc):.1%}"]
    if n_folds is not None:
        parts.append(f"{n_folds} folds")
    if lift is not None:
        parts.append(f"vs majority {float(lift):+.1%}")
    return " · ".join(parts)


def _print_predictions(out) -> None:
    path = out.attrs.get("output_path")
    mw = int(out["matchweek"].iloc[0])
    season = out["season"].iloc[0]
    typer.echo(f"Matchweek {mw} ({season})")
    accuracy = _load_accuracy_summary()
    if accuracy:
        typer.echo(accuracy)
    typer.echo(f"wrote {path}")
    importance_path = out.attrs.get("importance_path")
    if importance_path:
        typer.echo(f"wrote {importance_path}")
    _print_feature_importance()
    typer.echo("")
    for _, row in out.iterrows():
        for line in format_prediction_lines(row):
            typer.echo(line)
        typer.echo("")

app = typer.Typer(
    add_completion=False,
    help="Premier League match predictor (Fotmob + classical ML).",
)


def _pick_match(matches: list[dict], finished: bool) -> dict | None:
    for match in matches:
        status = match.get("status") or {}
        finished_flag = bool(status.get("finished"))
        started_flag = bool(status.get("started"))
        if finished and finished_flag:
            return match
        if not finished and not started_flag and not finished_flag:
            return match
    return None


@app.command()
def probe() -> None:
    """Fetch and cache sample Fotmob league/match payloads."""
    ensure_dirs()
    client = FotmobClient()
    league = client.get_league(PL_LEAGUE_ID)
    path = client.save_json("league_47_overview.json", league)
    typer.echo(f"saved {path}")

    all_matches = (league.get("fixtures") or {}).get("allMatches") or []
    finished = _pick_match(all_matches, finished=True)
    upcoming = _pick_match(all_matches, finished=False)

    if finished:
        match_id = finished["id"]
        details = client.get_match_data(match_id, page_url=finished.get("pageUrl"))
        path = client.save_json(f"match_{match_id}_finished.json", details)
        typer.echo(f"saved finished match {match_id} -> {path}")
    else:
        typer.echo("no finished match found")

    if upcoming:
        match_id = upcoming["id"]
        details = client.get_match_data(match_id, page_url=upcoming.get("pageUrl"))
        path = client.save_json(f"match_{match_id}_upcoming.json", details)
        typer.echo(f"saved upcoming match {match_id} -> {path}")
    else:
        typer.echo("no upcoming match found")

    for season in ("2023/2024", "2024/2025", "2025/2026"):
        historical = client.get_league(PL_LEAGUE_ID, season=season)
        path = client.save_json(
            f"league_47_{season.replace('/', '-')}.json", historical
        )
        n = len((historical.get("fixtures") or {}).get("allMatches") or [])
        typer.echo(f"saved {season}: {n} matches -> {path}")


@app.command("bootstrap")
def bootstrap_cmd(
    seasons: Optional[str] = typer.Option(
        None,
        help="Comma-separated Fotmob seasons (default: seed years + current)",
    ),
) -> None:
    """Load seed CSVs and overlay Fotmob history into matches.parquet."""
    from match_predictor.ingest import default_bootstrap_seasons

    if seasons:
        season_list = [s.strip() for s in seasons.split(",") if s.strip()]
    else:
        season_list = default_bootstrap_seasons()
    typer.echo(f"bootstrapping seasons: {', '.join(season_list)}")
    df = bootstrap_from_seed_and_fotmob(seasons=season_list)
    finished = int(df["status"].eq("finished").sum())
    scheduled = int(df["status"].eq("scheduled").sum())
    typer.echo(
        f"wrote {MATCHES_PARQUET} rows={len(df)} finished={finished} scheduled={scheduled}"
    )


@app.command()
def sync() -> None:
    """Pull the current Premier League season from Fotmob and upsert locally."""
    from match_predictor.match_details import enrich_recent_and_upcoming

    if not MATCHES_PARQUET.exists():
        typer.echo("No matches.parquet yet; running bootstrap first...")
        bootstrap_cmd()
        return
    df = sync_current_season()
    upcoming = get_upcoming_matchweek(df)
    typer.echo(
        f"synced -> {MATCHES_PARQUET} rows={len(df)} "
        f"next_mw={upcoming['matchweek'].iloc[0] if not upcoming.empty else 'none'} "
        f"fixtures={len(upcoming)}"
    )
    summary = enrich_recent_and_upcoming(recent_finished_limit=20)
    typer.echo(
        "enriched (light): "
        f"cache={summary['cache_parsed']} "
        f"upcoming_fetched={summary['upcoming_fetched']} "
        f"recent_fetched={summary['recent_fetched']} "
        f"rate_limited={summary['stopped_rate_limit']}"
    )


@app.command()
def enrich(
    finished_only: bool = typer.Option(True, help="Include finished matches"),
    upcoming: bool = typer.Option(True, help="Also refresh next matchweek details"),
    force: bool = typer.Option(False, help="Refetch even if cached"),
    limit: Optional[int] = typer.Option(
        None, help="Max matches to process (recommended while backfilling)"
    ),
    sleep: float = typer.Option(
        1.5, help="Sleep seconds after each network fetch (be kind to Fotmob)"
    ),
    cache_only: bool = typer.Option(
        False, help="Only parse local cached JSON; no network"
    ),
) -> None:
    """Backfill/incremental match-page data into match_team_stats.parquet."""
    from match_predictor.match_details import enrich_from_cache_only, enrich_match_details
    from match_predictor.paths import MATCH_TEAM_STATS_PARQUET

    if not MATCHES_PARQUET.exists():
        raise typer.Exit("No matches.parquet; run bootstrap/sync first")

    if cache_only:
        summary = enrich_from_cache_only()
        typer.echo(
            f"cache-only -> {MATCH_TEAM_STATS_PARQUET} "
            f"parsed={summary['parsed']} rows={summary['rows']} "
            f"prematch={summary.get('prematch_rows', 0)} failed={summary['failed']}"
        )
        return

    summary = enrich_match_details(
        finished_only=finished_only,
        include_upcoming=upcoming,
        force=force,
        limit=limit,
        sleep_s=sleep,
        network=True,
    )
    typer.echo(
        f"enriched -> {MATCH_TEAM_STATS_PARQUET} "
        f"fetched={summary['fetched']} parsed={summary['parsed']} "
        f"failed={summary['failed']} targets={summary['targets']} "
        f"prematch={summary.get('prematch_rows', 0)} "
        f"rate_limited={summary.get('stopped_rate_limit', 0)}"
    )
    if summary.get("stopped_rate_limit"):
        typer.echo(
            "Stopped early after a rate limit. Re-run later; cached files will be reused."
        )


@app.command()
def train(
    test_matchweeks: int = typer.Option(
        4, help="Matchweeks per walk-forward test fold"
    ),
) -> None:
    """Walk-forward evaluate, then refit on all completed matches."""
    if not MATCHES_PARQUET.exists():
        typer.echo("No matches.parquet yet; running bootstrap first...")
        bootstrap_cmd()
    metrics = train_model(test_matchweeks=test_matchweeks)
    summary = {
        "evaluation": metrics.get("evaluation"),
        "n_folds": metrics.get("n_folds"),
        "n_train_final": metrics.get("n_train_final"),
        "accuracy_mean": metrics.get("accuracy_mean"),
        "accuracy_std": metrics.get("accuracy_std"),
        "majority_baseline_mean": metrics.get("majority_baseline_mean"),
        "table_only_accuracy_mean": metrics.get("table_only_accuracy_mean"),
        "lift_vs_majority_mean": metrics.get("lift_vs_majority_mean"),
        "lift_vs_table_only_mean": metrics.get("lift_vs_table_only_mean"),
    }
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"wrote {METRICS_PATH}")
    _print_feature_importance()


@app.command()
def predict() -> None:
    """Predict the next scheduled Premier League matchweek."""
    from match_predictor.match_details import enrich_match_details

    if not MATCHES_PARQUET.exists():
        raise typer.Exit("No matches data; run sync/bootstrap first")
    # Refresh predicted lineups / injuries for the upcoming MW only (~10 calls).
    summary = enrich_match_details(
        finished_only=False,
        include_upcoming=True,
        sleep_s=1.5,
        network=True,
    )
    typer.echo(
        f"upcoming details: fetched={summary['fetched']} parsed={summary['parsed']} "
        f"rate_limited={summary.get('stopped_rate_limit', 0)}"
    )
    out = predict_upcoming()
    _print_predictions(out)


@app.command("run-weekly")
def run_weekly() -> None:
    """Weekly workflow: sync → light enrich → train → predict."""
    from match_predictor.match_details import enrich_recent_and_upcoming

    if not MATCHES_PARQUET.exists():
        bootstrap_cmd()
    else:
        df = sync_current_season()
        upcoming = get_upcoming_matchweek(df)
        typer.echo(
            f"synced -> {MATCHES_PARQUET} rows={len(df)} "
            f"next_mw={upcoming['matchweek'].iloc[0] if not upcoming.empty else 'none'} "
            f"fixtures={len(upcoming)}"
        )

    summary = enrich_recent_and_upcoming(recent_finished_limit=20)
    typer.echo(
        "enriched (light): "
        f"cache={summary['cache_parsed']} "
        f"upcoming_fetched={summary['upcoming_fetched']} "
        f"recent_fetched={summary['recent_fetched']} "
        f"rate_limited={summary['stopped_rate_limit']}"
    )

    metrics = train_model(test_matchweeks=4)
    summary_metrics = {
        "accuracy_mean": metrics.get("accuracy_mean"),
        "lift_vs_majority_mean": metrics.get("lift_vs_majority_mean"),
        "lift_vs_table_only_mean": metrics.get("lift_vs_table_only_mean"),
        "n_folds": metrics.get("n_folds"),
    }
    typer.echo(json.dumps(summary_metrics, indent=2))
    typer.echo(f"wrote {METRICS_PATH}")
    _print_feature_importance()
    typer.echo("")

    out = predict_upcoming()
    _print_predictions(out)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
