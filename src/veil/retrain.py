"""Feedback retraining with champion and challenger (M11).

    python -m veil.retrain --feedback feedback.json    # gate, train challenger, compare, maybe promote
    python -m veil.retrain --dry-run                   # sandboxed demo: one promotion, one rejection, one skip
    python -m veil.retrain --rollback <model_version>  # restore an archived champion

Rules:
- Gate: run only if at least MIN_NEW_FEEDBACK new, usable corrections exist; otherwise exit and say why.
- Usable feedback: deduplicated by text, conflicting labels for the same text dropped, and any text that
  is also in the frozen test or validation split dropped (feedback must never leak into the exam).
- Challenger: the champion's vocabulary and C, trained on the original training split plus feedback.
  The vocabulary stays fixed so size and latency stay comparable; a vocabulary refresh is a full
  `python -m veil.train` run.
- Exam: both models are scored from their exported JSON on the frozen test split, with each model's
  threshold chosen on the validation split.
- Promote only if test F1 improves by at least PROMOTION_MARGIN, PR-AUC does not drop, and size and
  latency stay within budget. The old champion is archived for rollback.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.pipeline import Pipeline

from veil.evaluate import choose_threshold, compute_metrics
from veil.export import CHAMPION_JSON, EXTENSION_MODEL, pipeline_to_dict, round_pipeline, write_model
from veil.scoring import LinearModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS = PROJECT_ROOT / "models"
REGISTRY = MODELS / "registry.json"
ARCHIVE = MODELS / "archive"
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"

MIN_NEW_FEEDBACK = 300
PROMOTION_MARGIN = 0.005  # absolute test F1
SIZE_BUDGET_BYTES = 5_000_000
LATENCY_BUDGET_MS = 50.0  # median per review, Python reference scorer
LATENCY_SAMPLE = 500


@dataclass
class Exam:
    model_version: str
    threshold: float
    test: dict[str, Any]
    size_bytes: int
    latency_ms_median: float


@dataclass
class Decision:
    promote: bool
    reasons: list[str]
    champion: Exam
    challenger: Exam


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------


def usable_feedback(rows: list[dict[str, Any]], exam_texts: set[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Deduplicate, drop conflicts, and drop anything that appears in the exam splits."""
    df = pd.DataFrame(rows, columns=["text", "user_label"]) if rows else pd.DataFrame(columns=["text", "user_label"])
    stats = {"received": len(df)}
    df = df[df["text"].astype(str).str.strip() != ""]
    df["user_label"] = df["user_label"].astype(bool).astype(int)
    labels_per_text = df.groupby("text")["user_label"].nunique()
    conflicted = set(labels_per_text[labels_per_text > 1].index)
    df = df[~df["text"].isin(conflicted)].drop_duplicates("text")
    stats["conflicting_texts_dropped"] = len(conflicted)
    in_exam = df["text"].isin(exam_texts)
    stats["in_exam_splits_dropped"] = int(in_exam.sum())
    df = df[~in_exam].reset_index(drop=True)
    stats["usable"] = len(df)
    return df, stats


# ---------------------------------------------------------------------------
# Exam and decision
# ---------------------------------------------------------------------------


def examine(model_path: Path, val: tuple[list[str], np.ndarray], test: tuple[list[str], np.ndarray]) -> Exam:
    """Score an exported model exactly as shipped: JSON scorer, val-chosen threshold, frozen test set."""
    model = LinearModel.load(model_path)
    p_val = np.array([model.predict_proba(t) for t in val[0]])
    p_test = np.array([model.predict_proba(t) for t in test[0]])
    thr = choose_threshold(val[1], p_val)
    times = []
    for text in test[0][:LATENCY_SAMPLE]:
        t0 = time.perf_counter()
        model.score(text)
        times.append((time.perf_counter() - t0) * 1000)
    return Exam(model.model_version, thr, compute_metrics(test[1], p_test, thr), model_path.stat().st_size,
                float(np.median(times)))


def decide(champion: Exam, challenger: Exam, margin: float = PROMOTION_MARGIN) -> Decision:
    reasons, ok = [], True
    gain = challenger.test["f1"] - champion.test["f1"]
    if gain >= margin:
        reasons.append(f"F1 +{gain:.4f} >= margin {margin}")
    else:
        ok = False
        reasons.append(f"F1 change {gain:+.4f} < margin {margin}")
    if challenger.test["pr_auc"] < champion.test["pr_auc"]:
        ok = False
        reasons.append(f"PR-AUC dropped {challenger.test['pr_auc'] - champion.test['pr_auc']:+.4f}")
    if challenger.size_bytes > SIZE_BUDGET_BYTES:
        ok = False
        reasons.append(f"size {challenger.size_bytes:,} B > budget {SIZE_BUDGET_BYTES:,} B")
    if challenger.latency_ms_median > LATENCY_BUDGET_MS:
        ok = False
        reasons.append(f"latency {challenger.latency_ms_median:.2f} ms > budget {LATENCY_BUDGET_MS} ms")
    return Decision(ok, reasons, champion, challenger)


# ---------------------------------------------------------------------------
# Training a challenger
# ---------------------------------------------------------------------------


def train_challenger(
    vec: Any, X_train: sp.csr_matrix, y_train: np.ndarray, feedback: pd.DataFrame, C: float,
    val_texts: list[str], val_y: np.ndarray, out_path: Path, prefix: str = "lr-ch",
) -> Path:
    from veil.train import _fit_lr, _model_version

    if len(feedback):
        X = sp.vstack([X_train, vec.transform(feedback["text"].tolist())]).tocsr()
        y = np.concatenate([y_train, feedback["user_label"].to_numpy()])
    else:
        X, y = X_train, y_train
    clf = _fit_lr(X, y, C)
    pipe = round_pipeline(Pipeline([("tfidf", joblib.load(_vectorizer_path())), ("clf", clf)]))
    thr = choose_threshold(val_y, pipe.predict_proba(val_texts)[:, 1])
    payload = pipeline_to_dict(pipe, thr, _model_version(prefix, pipe),
                               extra={"C": C, "n_train": int(len(y)), "n_feedback": int(len(feedback))})
    write_model(payload, out_path)
    joblib.dump(pipe, out_path.with_suffix(".joblib"))  # golden files are generated from the sklearn pipeline
    return out_path


def _vectorizer_path() -> Path:
    from veil.train import FEATURE_CACHE

    return FEATURE_CACHE / "vectorizer.joblib"


# ---------------------------------------------------------------------------
# Registry, promotion, rollback
# ---------------------------------------------------------------------------


def _registry(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {"champion": None, "history": []}


def promote(challenger_path: Path, decision: Decision, champion_path: Path = CHAMPION_JSON,
            extension_path: Path | None = EXTENSION_MODEL, registry_path: Path = REGISTRY,
            archive_dir: Path = ARCHIVE) -> None:
    old = LinearModel.load(champion_path).model_version
    (archive_dir / old).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(champion_path, archive_dir / old / "model.json")
    shutil.copyfile(challenger_path, champion_path)
    pipeline = challenger_path.with_suffix(".joblib")
    if pipeline.exists():
        old_pipeline = champion_path.parent / "pipeline.joblib"
        if old_pipeline.exists():
            shutil.copyfile(old_pipeline, archive_dir / old / "pipeline.joblib")
        shutil.copyfile(pipeline, old_pipeline)
    if extension_path is not None:
        shutil.copyfile(challenger_path, extension_path)
    reg = _registry(registry_path)
    reg["champion"] = decision.challenger.model_version
    reg["history"].append({"event": "promoted", "at": _now(), "from": old, "to": decision.challenger.model_version,
                           "reasons": decision.reasons})
    registry_path.write_text(json.dumps(reg, indent=2) + "\n")


def rollback(version: str, champion_path: Path = CHAMPION_JSON, extension_path: Path | None = EXTENSION_MODEL,
             registry_path: Path = REGISTRY, archive_dir: Path = ARCHIVE) -> None:
    src = archive_dir / version / "model.json"
    if not src.exists():
        raise FileNotFoundError(f"no archived model {version} in {archive_dir}")
    current = LinearModel.load(champion_path).model_version
    (archive_dir / current).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(champion_path, archive_dir / current / "model.json")
    shutil.copyfile(src, champion_path)
    for name in ("pipeline.joblib",):
        if (archive_dir / version / name).exists():
            if (champion_path.parent / name).exists():
                shutil.copyfile(champion_path.parent / name, archive_dir / current / name)
            shutil.copyfile(archive_dir / version / name, champion_path.parent / name)
    if extension_path is not None:
        shutil.copyfile(src, extension_path)
    reg = _registry(registry_path)
    reg["champion"] = version
    reg["history"].append({"event": "rollback", "at": _now(), "from": current, "to": version})
    registry_path.write_text(json.dumps(reg, indent=2) + "\n")


def _now() -> str:
    from veil.train import _now as now

    return now()


def _log_mlflow(name: str, decision: Decision) -> None:
    from veil.train import _log_mlflow as log

    path = Path(tempfile.mkstemp(suffix=".json")[1])
    path.write_text(json.dumps(asdict(decision), indent=2))
    log(name, {"champion": decision.champion.model_version, "challenger": decision.challenger.model_version,
               "promote": decision.promote},
        {"champion_test_f1": decision.champion.test["f1"], "challenger_test_f1": decision.challenger.test["f1"]},
        path)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def _splits() -> tuple[pd.DataFrame, Any, dict[str, sp.csr_matrix], dict[str, np.ndarray]]:
    from veil.data import load_labelled
    from veil.train import build_features

    df = load_labelled()
    vec, X, y = build_features(df)
    return df, vec, X, y


def run(feedback_rows: list[dict[str, Any]], min_new: int = MIN_NEW_FEEDBACK) -> dict[str, Any]:
    df, vec, X, y = _splits()
    exam_texts = set(df.loc[df["split"].isin(["val", "test"]), "text"])
    fb, stats = usable_feedback(feedback_rows, exam_texts)
    out: dict[str, Any] = {"at": _now(), "feedback": stats, "min_new_feedback": min_new}
    if stats["usable"] < min_new:
        out["result"] = "skipped"
        out["why"] = f"{stats['usable']} usable corrections < minimum {min_new}; nothing to retrain on"
        print(out["why"])
        (RESULTS_DIR / "retrain_last.json").write_text(json.dumps(out, indent=2) + "\n")
        return out
    val = (df.loc[df["split"] == "val", "text"].tolist(), y["val"])
    test = (df.loc[df["split"] == "test", "text"].tolist(), y["test"])
    C = json.loads(CHAMPION_JSON.read_text()).get("meta", {}).get("C", 0.5)
    ch_path = MODELS / "challengers" / "challenger.json"
    ch_path.parent.mkdir(parents=True, exist_ok=True)
    train_challenger(vec, X["train"], y["train"], fb, C, val[0], val[1], ch_path)
    decision = decide(examine(CHAMPION_JSON, val, test), examine(ch_path, val, test))
    _log_mlflow("retrain", decision)
    if decision.promote:
        promote(ch_path, decision)
    out |= {"result": "promoted" if decision.promote else "rejected", "decision": asdict(decision)}
    (RESULTS_DIR / "retrain_last.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["result"], "-", "; ".join(decision.reasons))
    return out


def dry_run(seed: int = 42, n_feedback: int = 400) -> dict[str, Any]:
    """Sandboxed demo of the loop on seeded, simulated corrections. Never touches the real champion.

    - skip:    40 corrections -> gate stops the run
    - promote: champion trained on 5% of the training split; challenger on the full split plus
               400 simulated correct corrections -> must be promoted
    - reject:  champion = full split; challenger = full split with 30% of labels flipped plus 400
               simulated wrong corrections -> must be rejected
    Simulated corrections are training-split reviews that were held out of both models, with their
    dataset label (correct) or flipped label (wrong).
    """
    from veil.train import _fit_lr

    df, vec, X, y = _splits()
    rng = np.random.default_rng(seed)
    C = json.loads(CHAMPION_JSON.read_text()).get("meta", {}).get("C", 0.5)
    train_text = df.loc[df["split"] == "train", "text"].reset_index(drop=True)
    n = X["train"].shape[0]
    held = rng.choice(n, size=n_feedback, replace=False)
    base = np.setdiff1d(np.arange(n), held)
    val = (df.loc[df["split"] == "val", "text"].tolist(), y["val"])
    test = (df.loc[df["split"] == "test", "text"].tolist(), y["test"])
    exam_texts = set(val[0]) | set(test[0])
    correct = [{"text": train_text[i], "user_label": bool(y["train"][i])} for i in held]
    wrong = [{"text": train_text[i], "user_label": not bool(y["train"][i])} for i in held]

    report: dict[str, Any] = {"at": _now(), "seed": seed, "n_simulated_feedback": n_feedback,
                              "note": "simulated corrections; no real user feedback is involved"}
    fb_small, stats = usable_feedback(correct[:40], exam_texts)
    report["skip"] = {"feedback": stats, "result": "skipped" if stats["usable"] < MIN_NEW_FEEDBACK else "ran"}

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp)
        reg, arch = sandbox / "registry.json", sandbox / "archive"

        def export_lr(clf_rows: np.ndarray, labels: np.ndarray, path: Path, prefix: str) -> Path:
            clf = _fit_lr(X["train"][clf_rows], labels, C)
            pipe = round_pipeline(Pipeline([("tfidf", joblib.load(_vectorizer_path())), ("clf", clf)]))
            thr = choose_threshold(val[1], pipe.predict_proba(val[0])[:, 1])
            write_model(pipeline_to_dict(pipe, thr, f"{prefix}-{path.stem}"), path)
            return path

        # Scenario: promote
        weak_rows = rng.choice(base, size=int(0.05 * len(base)), replace=False)
        champ = export_lr(weak_rows, y["train"][weak_rows], sandbox / "weak_champion.json", "sim")
        fb, _ = usable_feedback(correct, exam_texts)
        better = train_challenger(vec, X["train"][base], y["train"][base], fb, C, val[0], val[1],
                                  sandbox / "better.json", prefix="sim-better")
        d1 = decide(examine(champ, val, test), examine(better, val, test))
        if d1.promote:
            promote(better, d1, champion_path=champ, extension_path=None, registry_path=reg, archive_dir=arch)
        report["promote"] = {"expected": "promoted", "result": "promoted" if d1.promote else "rejected",
                             "decision": asdict(d1)}

        # Scenario: reject
        strong = export_lr(base, y["train"][base], sandbox / "strong_champion.json", "sim")
        noisy = y["train"][base].copy()
        flip = rng.random(len(noisy)) < 0.30
        noisy[flip] = 1 - noisy[flip]
        fb_wrong, _ = usable_feedback(wrong, exam_texts)
        worse = train_challenger(vec, X["train"][base], noisy, fb_wrong, C, val[0], val[1],
                                 sandbox / "worse.json", prefix="sim-worse")
        d2 = decide(examine(strong, val, test), examine(worse, val, test))
        report["reject"] = {"expected": "rejected", "result": "promoted" if d2.promote else "rejected",
                            "decision": asdict(d2)}

        # Rollback path, exercised in the sandbox.
        if d1.promote:
            rollback(d1.champion.model_version, champion_path=champ, extension_path=None, registry_path=reg,
                     archive_dir=arch)
            report["rollback"] = {"restored": LinearModel.load(champ).model_version,
                                  "registry": json.loads(reg.read_text())}

    ok = report["promote"]["result"] == "promoted" and report["reject"]["result"] == "rejected" \
        and report["skip"]["result"] == "skipped"
    report["passed"] = ok
    (RESULTS_DIR / "retrain_dry_run.json").write_text(json.dumps(report, indent=2) + "\n")
    for k in ("skip", "promote", "reject"):
        r = report[k]
        why = "; ".join(r["decision"]["reasons"]) if "decision" in r else json.dumps(r["feedback"])
        print(f"{k:8s} -> {r['result']:9s} {why}")
    print("dry run", "PASSED" if ok else "FAILED")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feedback", type=Path, help="JSON list of {text, user_label} rows (e.g. API export)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rollback", metavar="MODEL_VERSION")
    parser.add_argument("--min-new", type=int, default=MIN_NEW_FEEDBACK)
    args = parser.parse_args()
    if args.dry_run:
        raise SystemExit(0 if dry_run()["passed"] else 1)
    if args.rollback:
        rollback(args.rollback)
        print(f"champion is now {args.rollback}; regenerate golden files: python -m veil.export --golden")
        return
    if args.feedback is None:
        parser.error("give --feedback, --dry-run, or --rollback")
    run(json.loads(args.feedback.read_text()), min_new=args.min_new)


if __name__ == "__main__":
    main()
