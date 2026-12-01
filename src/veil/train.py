"""Train and evaluate models on the frozen movie-level split (M3).

Stages (run in order; later stages reuse cached features):

    python -m veil.train lr            # TF-IDF + logistic regression, C sweep, champion export
    python -m veil.train random-split  # same model on a review-level split, for contrast only
    python -m veil.train xgb           # XGBoost on the same TF-IDF features

Outputs:
    docs/results/lr.json, random_split.json, xgb.json     measured metrics
    models/champion/model.json, pipeline.joblib            the on-device model
    extension/model/model.json                             copy shipped in the extension
    data/processed/features_v1/                            cached sparse matrices (gitignored)
    data/processed/preds_*.parquet                         per-review predictions (gitignored)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from veil.data import PROJECT_ROOT, load_labelled
from veil.evaluate import choose_threshold, compute_metrics, reliability_table, trivial_baselines
from veil.export import (
    CHAMPION_JSON,
    EXTENSION_MODEL,
    pipeline_to_dict,
    round_pipeline,
    verify_export,
    write_model,
)
from veil.features import DEFAULT_MAX_FEATURES, DEFAULT_MIN_DF, build_vectorizer
from veil.scoring import LinearModel

SEED = 42
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
FEATURE_CACHE = PROJECT_ROOT / "data" / "processed" / "features_v1"
PRED_DIR = PROJECT_ROOT / "data" / "processed"
CHAMPION_DIR = PROJECT_ROOT / "models" / "champion"
C_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _env() -> dict[str, str]:
    import sklearn

    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "machine": platform.machine(), "platform": platform.platform()}


def _write_json(payload: dict[str, Any], name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    return path


def _log_mlflow(run_name: str, params: dict[str, Any], metrics: dict[str, float], artifact: Path) -> None:
    """Best effort: a tracking failure must not lose a finished training run."""
    try:
        import mlflow

        (PROJECT_ROOT / "mlruns").mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlruns' / 'mlflow.db'}")
        mlflow.set_experiment("veil")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.log_artifact(str(artifact))
    except Exception as exc:  # noqa: BLE001
        print(f"mlflow logging skipped: {exc!r}")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def build_features(
    df: pd.DataFrame, max_features: int = DEFAULT_MAX_FEATURES, min_df: int = DEFAULT_MIN_DF,
    cache: Path | None = FEATURE_CACHE,
) -> tuple[Any, dict[str, sp.csr_matrix], dict[str, np.ndarray]]:
    """Fit TF-IDF on train only, transform val/test. Cached on disk."""
    splits = ("train", "val", "test")
    if cache is not None and (cache / "vectorizer.joblib").exists():
        print(f"loading cached features from {cache.relative_to(PROJECT_ROOT)}")
        vec = joblib.load(cache / "vectorizer.joblib")
        X = {s: sp.load_npz(cache / f"X_{s}.npz").tocsr() for s in splits}
        y = {s: np.load(cache / f"y_{s}.npy") for s in splits}
        return vec, X, y
    vec = build_vectorizer(max_features=max_features, min_df=min_df)
    X, y = {}, {}
    t = time.perf_counter()
    train = df[df["split"] == "train"]
    X["train"] = vec.fit_transform(train["text"].tolist()).tocsr()
    y["train"] = train["label"].to_numpy()
    print(f"fit tfidf on {len(train):,} train reviews in {time.perf_counter() - t:.0f}s "
          f"({len(vec.vocabulary_):,} features)")
    for s in ("val", "test"):
        part = df[df["split"] == s]
        X[s] = vec.transform(part["text"].tolist()).tocsr()
        y[s] = part["label"].to_numpy()
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        joblib.dump(vec, cache / "vectorizer.joblib")
        for s in splits:
            sp.save_npz(cache / f"X_{s}.npz", X[s])
            np.save(cache / f"y_{s}.npy", y[s])
    return vec, X, y


def _fit_lr(X: sp.csr_matrix, y: np.ndarray, C: float) -> LogisticRegression:
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear",
                             random_state=SEED)
    return clf.fit(X, y)


# ---------------------------------------------------------------------------
# Stage: logistic regression (the champion candidate)
# ---------------------------------------------------------------------------


def stage_lr() -> dict[str, Any]:
    df = load_labelled()
    vec, X, y = build_features(df)

    sweep = []
    for C in C_GRID:
        t = time.perf_counter()
        clf = _fit_lr(X["train"], y["train"], C)
        p_val = clf.predict_proba(X["val"])[:, 1]
        thr = choose_threshold(y["val"], p_val)
        m = compute_metrics(y["val"], p_val, thr)
        sweep.append({"C": C, "val_pr_auc": m["pr_auc"], "val_f1": m["f1"], "threshold": thr,
                      "fit_seconds": round(time.perf_counter() - t, 1)})
        print(f"C={C:<5} val PR-AUC {m['pr_auc']:.4f}  F1 {m['f1']:.4f} @ {thr:.3f}")
    best = max(sweep, key=lambda r: r["val_pr_auc"])
    C = best["C"]

    clf = _fit_lr(X["train"], y["train"], C)
    pipe = Pipeline([("tfidf", vec), ("clf", clf)])
    round_pipeline(pipe)  # D5: evaluate the weights we ship

    # Score val/test through the rounded pipeline end to end (text in, probability
    # out), so every reported number comes from the exact shipped weights.
    p = {s: pipe.predict_proba(df.loc[df["split"] == s, "text"].tolist())[:, 1] for s in ("val", "test")}
    threshold = choose_threshold(y["val"], p["val"])
    val_metrics = compute_metrics(y["val"], p["val"], threshold)
    test_metrics = compute_metrics(y["test"], p["test"], threshold)

    # Export and prove the JSON reproduces sklearn on held-out text.
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    version = _model_version("lr", pipe)
    payload = pipeline_to_dict(
        pipe, threshold=threshold, model_version=version,
        extra={"trained": _now(), "C": C, "max_features": vec.max_features, "min_df": vec.min_df,
               "split": "movie_split_v1", "val": val_metrics, "test": test_metrics},
    )
    CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
    write_model(payload, CHAMPION_JSON)
    shutil.copyfile(CHAMPION_JSON, EXTENSION_MODEL)
    joblib.dump(pipe, CHAMPION_DIR / "pipeline.joblib")
    model = LinearModel.load(CHAMPION_JSON)
    sample = test_df["text"].sample(2000, random_state=SEED).tolist()
    export_diff = verify_export(pipe, model, sample)

    # Latency of the Python reference scorer (the extension is measured separately).
    lat = _latency_ms(model, sample[:1000])

    pd.DataFrame({
        "movie_id": test_df["movie_id"], "label": y["test"], "proba": p["test"],
    }).to_parquet(PRED_DIR / "preds_lr_test.parquet")
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    pd.DataFrame({
        "movie_id": val_df["movie_id"], "label": y["val"], "proba": p["val"],
    }).to_parquet(PRED_DIR / "preds_lr_val.parquet")

    result = {
        "model": "tfidf_logreg",
        "model_version": version,
        "measured_at": _now(),
        "split": "movie-level (data/splits/movie_split_v1.csv)",
        "n_train": int(len(y["train"])), "n_val": int(len(y["val"])), "n_test": int(len(y["test"])),
        "features": {"max_features": vec.max_features, "min_df": vec.min_df,
                     "n_features": len(vec.vocabulary_), "ngram": "1-2", "sublinear_tf": True},
        "C_sweep": sweep,
        "chosen_C": C,
        "threshold_source": "max F1 on validation",
        "val": val_metrics,
        "test": test_metrics,
        "test_trivial_baselines": trivial_baselines(y["test"]),
        "test_reliability": reliability_table(y["test"], p["test"]),
        "export": {"model_json_bytes": CHAMPION_JSON.stat().st_size,
                   "max_abs_diff_sklearn_vs_json_on_2000_test_reviews": export_diff},
        "python_reference_latency_ms_per_review": lat,
        "env": _env(),
    }
    path = _write_json(result, "lr.json")
    _log_mlflow("lr", {"C": C, "max_features": vec.max_features, "min_df": vec.min_df,
                       "model_version": version},
                {f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)}, path)
    _print_metrics("LR test", test_metrics)
    return result


def _model_version(prefix: str, pipe: Pipeline) -> str:
    clf = pipe.named_steps["clf"]
    digest = hashlib.sha256(np.asarray(clf.coef_, dtype=np.float64).tobytes()).hexdigest()[:8]
    return f"{prefix}-{datetime.now(UTC):%Y%m%d}-{digest}"


def _latency_ms(model: LinearModel, texts: list[str]) -> dict[str, float]:
    times = []
    for text in texts:
        t = time.perf_counter()
        model.score(text)
        times.append((time.perf_counter() - t) * 1000)
    arr = np.array(times)
    return {"median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)),
            "mean": float(arr.mean()), "n": len(texts)}


def _print_metrics(label: str, m: dict[str, Any]) -> None:
    print(f"{label}: PR-AUC {m['pr_auc']:.4f}  ROC-AUC {m['roc_auc']:.4f}  F1 {m['f1']:.4f}  "
          f"P {m['precision']:.4f}  R {m['recall']:.4f}  @ {m['threshold']:.3f}  ECE {m['ece']:.3f}")


# ---------------------------------------------------------------------------
# Stage: review-level random split (contrast only; never used for decisions)
# ---------------------------------------------------------------------------


def stage_random_split() -> dict[str, Any]:
    lr = json.loads((RESULTS_DIR / "lr.json").read_text())
    C = lr["chosen_C"]
    df = load_labelled()
    rng = np.random.default_rng(SEED)
    # Same 80/10/10 proportions as the movie split, but assigned per review.
    df["split"] = rng.choice(["train", "val", "test"], size=len(df), p=[0.8, 0.1, 0.1])
    vec, X, y = build_features(df, cache=None)
    clf = _fit_lr(X["train"], y["train"], C)
    p_val = clf.predict_proba(X["val"])[:, 1]
    p_test = clf.predict_proba(X["test"])[:, 1]
    thr = choose_threshold(y["val"], p_val)
    test_metrics = compute_metrics(y["test"], p_test, thr)
    share = _test_movies_seen_in_train(df)
    result = {
        "model": "tfidf_logreg", "measured_at": _now(),
        "split": "review-level random 80/10/10, seed 42 (CONTRAST ONLY: leaks movies across splits)",
        "chosen_C": C,
        "test": test_metrics,
        "movie_split_test_for_comparison": lr["test"],
        "share_of_random_test_reviews_whose_movie_is_in_train": share,
        "env": _env(),
    }
    _write_json(result, "random_split.json")
    _print_metrics("LR random-split test", test_metrics)
    return result


def _test_movies_seen_in_train(df: pd.DataFrame) -> float:
    train_movies = set(df.loc[df["split"] == "train", "movie_id"])
    test = df[df["split"] == "test"]
    return float(test["movie_id"].isin(train_movies).mean())


# ---------------------------------------------------------------------------
# Stage: XGBoost on the same features
# ---------------------------------------------------------------------------


def stage_xgb(n_estimators: int = 1000, max_depth: int = 6, learning_rate: float = 0.2) -> dict[str, Any]:
    import xgboost as xgb

    df = load_labelled()
    _, X, y = build_features(df)
    pos = y["train"].mean()
    clf = xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        subsample=0.8, colsample_bytree=0.3, tree_method="hist", max_bin=32,
        scale_pos_weight=(1 - pos) / pos, eval_metric="aucpr", early_stopping_rounds=30,
        random_state=SEED, n_jobs=-1,
    )
    t = time.perf_counter()
    clf.fit(X["train"], y["train"], eval_set=[(X["val"], y["val"])], verbose=10)
    fit_s = time.perf_counter() - t
    p_val = clf.predict_proba(X["val"])[:, 1]
    p_test = clf.predict_proba(X["test"])[:, 1]
    thr = choose_threshold(y["val"], p_val)
    val_metrics = compute_metrics(y["val"], p_val, thr)
    test_metrics = compute_metrics(y["test"], p_test, thr)

    XGB_DIR = PROJECT_ROOT / "models" / "xgb"
    XGB_DIR.mkdir(parents=True, exist_ok=True)
    model_path = XGB_DIR / "model.ubj"
    clf.save_model(model_path)

    # Latency: one review at a time, features included, like an API would do it.
    vec = joblib.load(FEATURE_CACHE / "vectorizer.joblib")
    texts = df.loc[df["split"] == "test", "text"].sample(300, random_state=SEED).tolist()
    times = []
    for text in texts:
        t = time.perf_counter()
        clf.predict_proba(vec.transform([text]))
        times.append((time.perf_counter() - t) * 1000)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    pd.DataFrame({"movie_id": test_df["movie_id"], "label": y["test"], "proba": p_test}).to_parquet(
        PRED_DIR / "preds_xgb_test.parquet")
    result = {
        "model": "tfidf_xgboost", "measured_at": _now(),
        "split": "movie-level (data/splits/movie_split_v1.csv)",
        "params": {"max_depth": max_depth, "learning_rate": learning_rate, "subsample": 0.8,
                   "colsample_bytree": 0.3, "max_bin": 32, "early_stopping_rounds": 30,
                   "n_estimators_cap": n_estimators},
        "best_iteration": int(clf.best_iteration), "fit_seconds": round(fit_s, 1),
        "threshold_source": "max F1 on validation",
        "val": val_metrics, "test": test_metrics,
        "model_bytes": model_path.stat().st_size,
        "python_latency_ms_per_review_incl_tfidf": {
            "median": float(np.median(times)), "p95": float(np.percentile(times, 95)), "n": len(times)},
        "env": {**_env(), "xgboost": xgb.__version__},
    }
    path = _write_json(result, "xgb.json")
    _log_mlflow("xgb", result["params"] | {"best_iteration": result["best_iteration"]},
                {f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)}, path)
    _print_metrics("XGB test", test_metrics)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Veil models on the movie-level split.")
    parser.add_argument("stage", nargs="?", default="lr", choices=["lr", "random-split", "xgb"])
    args = parser.parse_args()
    {"lr": stage_lr, "random-split": stage_random_split, "xgb": stage_xgb}[args.stage]()


if __name__ == "__main__":
    main()
