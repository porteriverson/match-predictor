from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline

from match_predictor.features import FEATURE_COLUMNS, build_feature_frame, training_matrix
from match_predictor.ingest import get_upcoming_matchweek, load_matches
from match_predictor.paths import METRICS_PATH, MODEL_PATH, PREDICTIONS_DIR, RANDOM_STATE, ensure_dirs
from match_predictor.teams import fotmob_id_to_team

TABLE_ONLY_COLUMNS = [
    "home_position",
    "away_position",
    "home_ppg_home",
    "away_ppg_away",
    "points_diff",
    "gd_diff",
    "form_diff",
]

FEATURE_LABELS: dict[str, str] = {
    "home_position": "Home league position",
    "away_position": "Away league position",
    "home_ppg_home": "Home PPG (home)",
    "away_ppg_away": "Away PPG (away)",
    "points_diff": "Points difference",
    "gd_diff": "Goal difference gap",
    "form_diff": "Recent form difference",
    "home_lag_xg_diff": "Home xG diff (last match)",
    "away_lag_xg_diff": "Away xG diff (last match)",
    "home_lag_rating": "Home Fotmob rating (last match)",
    "away_lag_rating": "Away Fotmob rating (last match)",
    "home_lag_possession": "Home possession (last match)",
    "away_lag_possession": "Away possession (last match)",
    "market_value_diff": "Squad market value difference",
    "home_injuries": "Home injuries",
    "away_injuries": "Away injuries",
    "home_suspensions": "Home suspensions",
    "away_suspensions": "Away suspensions",
}


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.08,
                    max_iter=200,
                    random_state=RANDOM_STATE,
                ),
            )
        ]
    )


def _chronological_keys(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["_season"] = out["season"].astype(str)
    out["_mw"] = pd.to_numeric(out["matchweek"], errors="coerce").fillna(0).astype(int)
    return out.sort_values(["_season", "_mw", "date", "match_id"], kind="mergesort")


def _majority_baseline_accuracy(y_train: pd.Series, y_test: pd.Series) -> float:
    majority = y_train.value_counts().idxmax()
    return float((y_test == majority).mean())


def _eval_once(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)
    preds = pipe.classes_[np.argmax(proba, axis=1)]
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "log_loss": float(log_loss(y_test, proba, labels=list(pipe.classes_))),
        "majority_baseline_accuracy": _majority_baseline_accuracy(y_train, y_test),
    }


def walk_forward_folds(
    featured: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_matchweeks: int = 4,
    min_train_rows: int = 200,
) -> list[dict[str, Any]]:
    """Expanding-window CV: train on all prior matchweeks, test on the next block."""
    eligible = _chronological_keys(featured.loc[X.index])
    eligible["_week_id"] = (
        eligible["_season"].astype(str) + "|" + eligible["_mw"].astype(str)
    )
    week_keys = (
        eligible[["_season", "_mw", "_week_id"]]
        .drop_duplicates()
        .sort_values(["_season", "_mw"], kind="mergesort")
        .reset_index(drop=True)
    )
    folds: list[dict[str, Any]] = []
    start = 0
    while start + test_matchweeks <= len(week_keys):
        test_keys = week_keys.iloc[start : start + test_matchweeks]
        train_keys = week_keys.iloc[:start]
        if len(train_keys) == 0:
            start += test_matchweeks
            continue

        test_ids = set(test_keys["_week_id"])
        train_ids = set(train_keys["_week_id"])
        is_test = eligible["_week_id"].isin(test_ids)
        is_train = eligible["_week_id"].isin(train_ids)

        train_idx = eligible.index[is_train]
        test_idx = eligible.index[is_test]
        if len(train_idx) < min_train_rows or len(test_idx) < 20:
            start += test_matchweeks
            continue

        X_train, y_train = X.loc[train_idx], y.loc[train_idx]
        X_test, y_test = X.loc[test_idx], y.loc[test_idx]

        pipe = build_pipeline()
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)
        preds = pipe.classes_[np.argmax(proba, axis=1)]
        full_acc = float(accuracy_score(y_test, preds))
        full_ll = float(log_loss(y_test, proba, labels=list(pipe.classes_)))
        maj = _majority_baseline_accuracy(y_train, y_test)

        base_cols = [c for c in TABLE_ONLY_COLUMNS if c in X.columns]
        baseline = _eval_once(
            X_train[base_cols], y_train, X_test[base_cols], y_test
        )

        season_start = str(test_keys.iloc[0]["_season"])
        mw_start = int(test_keys.iloc[0]["_mw"])
        season_end = str(test_keys.iloc[-1]["_season"])
        mw_end = int(test_keys.iloc[-1]["_mw"])
        folds.append(
            {
                "fold": len(folds) + 1,
                "test_window": f"{season_start} MW{mw_start} → {season_end} MW{mw_end}",
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "accuracy": full_acc,
                "log_loss": full_ll,
                "majority_baseline_accuracy": maj,
                "table_only_accuracy": baseline["accuracy"],
                "lift_vs_table_only": full_acc - baseline["accuracy"],
                "lift_vs_majority": full_acc - maj,
            }
        )
        start += test_matchweeks

    return folds


def feature_importance_ranking(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_repeats: int = 10,
) -> list[dict[str, Any]]:
    """Rank features by permutation importance (mean accuracy drop when shuffled)."""
    result = permutation_importance(
        pipe,
        X,
        y,
        scoring="accuracy",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
    )
    ranking: list[dict[str, Any]] = []
    for rank, col in enumerate(
        np.argsort(result.importances_mean)[::-1], start=1
    ):
        name = FEATURE_COLUMNS[col]
        ranking.append(
            {
                "rank": rank,
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "importance_mean": float(result.importances_mean[col]),
                "importance_std": float(result.importances_std[col]),
            }
        )
    return ranking


def format_feature_importance_lines(
    ranking: list[dict[str, Any]], *, top_n: int | None = None
) -> list[str]:
    """Human-readable lines for CLI output."""
    rows = ranking if top_n is None else ranking[:top_n]
    lines = ["Feature importance (permutation; higher = more predictive):"]
    for row in rows:
        imp = float(row["importance_mean"])
        std = float(row.get("importance_std", 0.0))
        label = row.get("label") or row["feature"]
        lines.append(f"  {int(row['rank']):2d}. {label:32s} {imp:+.3f} ± {std:.3f}")
    return lines


def train_model(
    matches: pd.DataFrame | None = None,
    test_matchweeks: int = 4,
    min_train_rows: int = 200,
) -> dict[str, Any]:
    """Evaluate with walk-forward CV, then refit on all completed matches for production."""
    ensure_dirs()
    matches = load_matches() if matches is None else matches
    featured = build_feature_frame(matches)
    X, y = training_matrix(featured)
    if len(X) < 50:
        raise RuntimeError(f"Not enough training rows: {len(X)}")

    eligible = featured.loc[X.index]
    folds = walk_forward_folds(
        eligible,
        X,
        y,
        test_matchweeks=test_matchweeks,
        min_train_rows=min_train_rows,
    )
    if not folds:
        raise RuntimeError("Could not build any walk-forward folds; need more history")

    accs = np.array([f["accuracy"] for f in folds], dtype=float)
    lls = np.array([f["log_loss"] for f in folds], dtype=float)
    maj = np.array([f["majority_baseline_accuracy"] for f in folds], dtype=float)
    table = np.array([f["table_only_accuracy"] for f in folds], dtype=float)

    metrics: dict[str, Any] = {
        "evaluation": "walk_forward",
        "test_matchweeks_per_fold": test_matchweeks,
        "n_folds": len(folds),
        "n_train_final": int(len(X)),
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "accuracy_min": float(accs.min()),
        "accuracy_max": float(accs.max()),
        "log_loss_mean": float(lls.mean()),
        "log_loss_std": float(lls.std(ddof=1)) if len(lls) > 1 else 0.0,
        "majority_baseline_mean": float(maj.mean()),
        "table_only_accuracy_mean": float(table.mean()),
        "lift_vs_majority_mean": float((accs - maj).mean()),
        "lift_vs_table_only_mean": float((accs - table).mean()),
        "folds": folds,
    }

    final_pipe = build_pipeline()
    final_pipe.fit(X, y)
    importance = feature_importance_ranking(final_pipe, X, y)
    metrics["feature_importance"] = importance

    artifact = {
        "pipeline": final_pipe,
        "feature_columns": FEATURE_COLUMNS,
        "classes": list(map(str, final_pipe.classes_)),
    }
    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_model(path: Path | None = None) -> dict[str, Any]:
    model_path = path or MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}; run train first")
    return joblib.load(model_path)


def _display_team_name(team_id: int, fallback: str) -> str:
    team = fotmob_id_to_team(int(team_id))
    if not team:
        return fallback
    return str(team.get("short_name") or team.get("name") or fallback)


def prediction_phrase(
    prediction: str,
    *,
    home_team: str,
    away_team: str,
    home_team_id: int | None = None,
    away_team_id: int | None = None,
) -> str:
    """Human label: 'Tottenham Win', 'Man City Win', or 'Draw'."""
    label = str(prediction).upper()
    if label == "D":
        return "Draw"
    home = (
        _display_team_name(home_team_id, home_team)
        if home_team_id is not None
        else home_team
    )
    away = (
        _display_team_name(away_team_id, away_team)
        if away_team_id is not None
        else away_team
    )
    if label == "H":
        return f"{home} Win"
    if label == "A":
        return f"{away} Win"
    return str(prediction)


def format_prediction_lines(row: pd.Series) -> list[str]:
    """Pretty CLI block for one fixture."""
    probs = "  ".join(
        f"{c}={float(row.get(f'prob_{c}', float('nan'))):.0%}"
        for c in ("H", "D", "A")
        if f"prob_{c}" in row.index
    )
    verdict = row.get("verdict") or prediction_phrase(
        str(row.get("prediction", "")),
        home_team=str(row["home_team"]),
        away_team=str(row["away_team"]),
        home_team_id=int(row["home_team_id"]) if pd.notna(row.get("home_team_id")) else None,
        away_team_id=int(row["away_team_id"]) if pd.notna(row.get("away_team_id")) else None,
    )
    return [
        f"{row['home_team']} vs {row['away_team']}",
        f"  {probs}",
        f"  {verdict}",
    ]


def predict_upcoming(
    matches: pd.DataFrame | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    ensure_dirs()
    matches = load_matches() if matches is None else matches
    upcoming = get_upcoming_matchweek(matches)
    if upcoming.empty:
        raise RuntimeError("No upcoming scheduled matchweek found")

    featured_all = build_feature_frame(matches)
    featured_upcoming = featured_all[
        featured_all["match_id"].isin(upcoming["match_id"])
    ].copy()
    artifact = load_model()
    pipe: Pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_columns"]
    for col in feature_cols:
        if col not in featured_upcoming.columns:
            featured_upcoming[col] = 0.0
    X = featured_upcoming[feature_cols].fillna(0.0)
    proba = pipe.predict_proba(X)
    classes = list(pipe.classes_)
    pred_idx = np.argmax(proba, axis=1)

    out = featured_upcoming[
        [
            "match_id",
            "season",
            "matchweek",
            "date",
            "home_team",
            "away_team",
            "home_team_id",
            "away_team_id",
        ]
    ].copy()
    out["prediction"] = [classes[i] for i in pred_idx]
    for i, label in enumerate(classes):
        out[f"prob_{label}"] = proba[:, i]
    out["verdict"] = [
        prediction_phrase(
            pred,
            home_team=str(home),
            away_team=str(away),
            home_team_id=int(hid),
            away_team_id=int(aid),
        )
        for pred, home, away, hid, aid in zip(
            out["prediction"],
            out["home_team"],
            out["away_team"],
            out["home_team_id"],
            out["away_team_id"],
        )
    ]

    if output_path is None:
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        season = str(out["season"].iloc[0]).replace("/", "-")
        mw = int(out["matchweek"].iloc[0])
        output_path = PREDICTIONS_DIR / f"{stamp}_mw{mw}_{season}.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    out.attrs["output_path"] = str(output_path)

    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            ranking = metrics.get("feature_importance")
            if isinstance(ranking, list) and ranking:
                importance_path = output_path.with_name(
                    f"{output_path.stem}_importance.json"
                )
                importance_path.write_text(
                    json.dumps(ranking, indent=2), encoding="utf-8"
                )
                out.attrs["importance_path"] = str(importance_path)
        except (OSError, json.JSONDecodeError):
            pass

    return out
