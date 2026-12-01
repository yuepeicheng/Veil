"""Label audit with confident learning (M9).

The labels are reviewers flagging their own reviews, so some are wrong. This
module does the automatic half of the audit:

1. Out-of-fold probabilities on the training set with 5-fold cross-validation
   grouped by movie (no movie is scored by a model that saw it).
2. cleanlab's confident-learning estimate of the noise rates, and a ranked list
   of likely mislabels.
3. Retrain without the flagged training reviews and score the ORIGINAL test labels.
4. Blinded review sheets for the hand audit (the half only a person can do).

    python -m veil.audit            # steps 1-4
    python -m veil.audit --score    # after hand review: estimate the real error rate

Caveat on step 1: the TF-IDF vocabulary and IDF are fitted on the whole
training split, including each held-out fold. That is unsupervised (no labels)
and shared by every fold, so it does not leak labels, but it is noted here.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from veil.data import PROJECT_ROOT, load_labelled
from veil.evaluate import choose_threshold, compute_metrics
from veil.train import RESULTS_DIR, SEED, _fit_lr, _now, build_features

AUDIT_DIR = PROJECT_ROOT / "data" / "audit"  # review sheets: small, committed
OOF_PATH = PROJECT_ROOT / "data" / "processed" / "oof_lr_train.parquet"
N_FLAGGED_SHEET = 200
N_CONTROL_SHEET = 100
N_TEST_SHEET = 200


def out_of_fold(C: float, n_splits: int = 5) -> pd.DataFrame:
    df = load_labelled()
    _, X, y = build_features(df)
    train = df[df["split"] == "train"].reset_index(drop=True)
    oof = np.zeros(len(train))
    folds = GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (fit_idx, held_idx) in enumerate(folds.split(X["train"], y["train"], groups=train["movie_id"])):
        clf = _fit_lr(X["train"][fit_idx], y["train"][fit_idx], C)
        oof[held_idx] = clf.predict_proba(X["train"][held_idx])[:, 1]
        print(f"fold {k + 1}/{n_splits} done")
    out = pd.DataFrame({"row": np.arange(len(train)), "movie_id": train["movie_id"],
                        "label": y["train"], "oof_proba": oof})
    out.to_parquet(OOF_PATH)
    return out


def confident_learning(oof: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    from cleanlab.count import compute_confident_joint, estimate_joint
    from cleanlab.filter import find_label_issues

    labels = oof["label"].to_numpy()
    pred_probs = np.column_stack([1 - oof["oof_proba"], oof["oof_proba"]])
    issues = find_label_issues(labels, pred_probs, filter_by="prune_by_noise_rate",
                               return_indices_ranked_by="self_confidence", n_jobs=1)
    cj = compute_confident_joint(labels, pred_probs)
    joint = estimate_joint(labels, pred_probs, confident_joint=cj)
    # joint[i][j] = P(given label i, true label j)
    stats = {
        "n_train": int(len(labels)),
        "n_flagged": int(len(issues)),
        "flagged_share": float(len(issues) / len(labels)),
        "flagged_given_spoiler": int(labels[issues].sum()),
        "flagged_given_not_spoiler": int((labels[issues] == 0).sum()),
        "estimated_joint_given_by_true": joint.tolist(),
        "estimated_noise_rate": float(joint[0][1] + joint[1][0]),
        "estimated_P_true_spoiler_given_label_not": float(joint[0][1] / joint[0].sum()),
        "estimated_P_true_not_given_label_spoiler": float(joint[1][0] / joint[1].sum()),
    }
    return issues, stats


def retrain_without(issues: np.ndarray, C: float) -> dict[str, Any]:
    df = load_labelled()
    _, X, y = build_features(df)
    keep = np.ones(X["train"].shape[0], dtype=bool)
    keep[issues] = False
    out = {}
    for name, mask in (("original", np.ones_like(keep)), ("cleaned", keep)):
        clf = _fit_lr(X["train"][mask], y["train"][mask], C)
        p_val = clf.predict_proba(X["val"])[:, 1]
        p_test = clf.predict_proba(X["test"])[:, 1]
        # Threshold from the (uncleaned) validation labels in both cases.
        thr = choose_threshold(y["val"], p_val)
        out[name] = {"n_train": int(mask.sum()), "test_original_labels": compute_metrics(y["test"], p_test, thr)}
        np.save(PROJECT_ROOT / "data" / "processed" / f"audit_test_proba_{name}.npy", p_test)
    return out


def write_sheets(oof: pd.DataFrame, issues: np.ndarray) -> dict[str, int]:
    """Blinded sheets: the reviewer sees text only, not the dataset label or the flag."""
    df = load_labelled(columns=["review_date"])
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    flagged = set(issues.tolist())
    # Uniform over ALL flagged reviews, so the hand-review error rate estimates the
    # precision of the whole flag set, not just its most confident end.
    flagged_pick = rng.choice(issues, size=min(N_FLAGGED_SHEET, len(issues)), replace=False)
    unflagged_pool = np.array([i for i in range(len(train)) if i not in flagged])
    control_pick = rng.choice(unflagged_pool, size=N_CONTROL_SHEET, replace=False)
    test_pick = rng.choice(len(test), size=N_TEST_SHEET, replace=False)

    rows = []
    for group, frame, picks in (("train_flagged", train, flagged_pick), ("train_control", train, control_pick),
                                ("test_random", test, test_pick)):
        for i in picks:
            r = frame.iloc[int(i)]
            rows.append({"group": group, "split": r["split"], "row": int(i), "movie_id": r["movie_id"],
                         "dataset_label": int(r["label"]),
                         "oof_proba": float(oof["oof_proba"].iloc[int(i)]) if group != "test_random" else None,
                         "title": r["review_summary"], "body": r["review_text"]})
    sheet = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sheet.insert(0, "item", [f"A{n:03d}" for n in range(1, len(sheet) + 1)])
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    key_cols = ["item", "group", "split", "row", "movie_id", "dataset_label", "oof_proba"]
    sheet[key_cols].to_csv(AUDIT_DIR / "audit_key.csv", index=False)
    blind = sheet[["item", "movie_id", "title", "body"]].copy()
    blind["your_label"] = ""  # fill with: spoiler / not / unsure
    blind["notes"] = ""
    blind.to_csv(AUDIT_DIR / "audit_sheet.csv", index=False)
    return {g: int((sheet["group"] == g).sum()) for g in sheet["group"].unique()}


def score_hand_review() -> dict[str, Any]:
    """After the sheet is filled in: estimated label-error rate per group."""
    sheet = pd.read_csv(AUDIT_DIR / "audit_sheet.csv", dtype=str).fillna("")
    key = pd.read_csv(AUDIT_DIR / "audit_key.csv")
    merged = key.merge(sheet[["item", "your_label"]], on="item")
    merged["your_label"] = merged["your_label"].str.strip().str.lower()
    done = merged[merged["your_label"].isin(["spoiler", "not"])].copy()
    done["human"] = (done["your_label"] == "spoiler").astype(int)
    done["wrong"] = done["human"] != done["dataset_label"]
    out: dict[str, Any] = {"measured_at": _now(), "reviewed": int(len(done)),
                           "unsure": int((merged["your_label"] == "unsure").sum()),
                           "blank": int((merged["your_label"] == "").sum())}
    for group, g in done.groupby("group"):
        k, n = int(g["wrong"].sum()), len(g)
        lo, hi = _wilson(k, n)
        out[group] = {"n": n, "label_errors": k, "error_rate": k / n, "wilson_95ci": [lo, hi]}
    (RESULTS_DIR / "label_audit_hand.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def prune_sweep(issues: np.ndarray, C: float, shares: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10)) -> list[dict]:
    """Remove only the most confident flags (issues are ranked by self-confidence)."""
    df = load_labelled()
    _, X, y = build_features(df)
    n = X["train"].shape[0]
    rows = []
    for share in shares:
        k = min(int(round(share * n)), len(issues))
        keep = np.ones(n, dtype=bool)
        keep[issues[:k]] = False
        clf = _fit_lr(X["train"][keep], y["train"][keep], C)
        thr = choose_threshold(y["val"], clf.predict_proba(X["val"])[:, 1])
        m = compute_metrics(y["test"], clf.predict_proba(X["test"])[:, 1], thr)
        rows.append({"removed_share_of_train": share, "removed": k, "test_pr_auc": m["pr_auc"], "test_f1": m["f1"]})
        print(f"pruned top {share:.0%} ({k:,}): test PR-AUC {m['pr_auc']:.4f}  F1 {m['f1']:.4f}")
    return rows


ERROR_CATEGORIES = ("implied_spoiler", "sarcasm", "vague_twist", "title_or_name_only", "label_wrong",
                    "general_ending_talk", "other")


def write_error_sample(n_each: int = 50) -> int:
    """M3 error analysis: 50 false positives and 50 false negatives from the VALIDATION split."""
    lr = json.loads((RESULTS_DIR / "lr.json").read_text())
    thr = lr["val"]["threshold"]
    preds = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "preds_lr_val.parquet")
    df = load_labelled()
    val = df[df["split"] == "val"].reset_index(drop=True)
    preds["pred"] = (preds["proba"] >= thr).astype(int)
    fp = preds[(preds["pred"] == 1) & (preds["label"] == 0)].sample(n_each, random_state=SEED)
    fn = preds[(preds["pred"] == 0) & (preds["label"] == 1)].sample(n_each, random_state=SEED)
    rows = []
    for kind, part in (("false_positive", fp), ("false_negative", fn)):
        for i, r in part.iterrows():
            rows.append({"kind": kind, "movie_id": r["movie_id"], "dataset_label": int(r["label"]),
                         "proba": round(float(r["proba"]), 4), "title": val.loc[i, "review_summary"],
                         "body": val.loc[i, "review_text"], "category": "", "notes": ""})
    out = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED)
    out.insert(0, "item", [f"E{n:03d}" for n in range(1, len(out) + 1)])
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(AUDIT_DIR / "error_sample.csv", index=False)
    return len(out)


def score_error_sample() -> dict[str, Any]:
    sheet = pd.read_csv(AUDIT_DIR / "error_sample.csv", dtype=str).fillna("")
    done = sheet[sheet["category"].str.strip() != ""]
    table = done.groupby(["kind", "category"]).size().unstack(fill_value=0)
    out = {"measured_at": _now(), "categorised": int(len(done)), "of": int(len(sheet)),
           "counts": {k: {c: int(v) for c, v in row.items()} for k, row in table.iterrows()}}
    (RESULTS_DIR / "error_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true", help="score a filled-in audit sheet")
    parser.add_argument("--sweep", action="store_true", help="only rerun the partial-pruning sweep")
    parser.add_argument("--errors", action="store_true", help="write the 100-mistake error-analysis sheet")
    parser.add_argument("--score-errors", action="store_true", help="tally a filled-in error sheet")
    args = parser.parse_args()
    if args.errors:
        print(f"wrote {write_error_sample()} rows to {AUDIT_DIR / 'error_sample.csv'}")
        return
    if args.score_errors:
        print(json.dumps(score_error_sample(), indent=2))
        return
    if args.score:
        print(json.dumps(score_hand_review(), indent=2))
        return
    if args.sweep:
        C = json.loads((RESULTS_DIR / "lr.json").read_text())["chosen_C"]
        issues, _ = confident_learning(pd.read_parquet(OOF_PATH))
        path = RESULTS_DIR / "label_audit.json"
        result = json.loads(path.read_text())
        result["prune_sweep"] = prune_sweep(issues, C)
        path.write_text(json.dumps(result, indent=2) + "\n")
        return
    C = json.loads((RESULTS_DIR / "lr.json").read_text())["chosen_C"]
    oof = pd.read_parquet(OOF_PATH) if OOF_PATH.exists() else out_of_fold(C)
    issues, stats = confident_learning(oof)
    print(json.dumps(stats, indent=2))
    retrain = retrain_without(issues, C)
    sheets = write_sheets(oof, issues)
    result = {"measured_at": _now(), "method": "cleanlab find_label_issues(prune_by_noise_rate) on 5-fold "
              "movie-grouped out-of-fold LR probabilities", "chosen_C": C, "confident_learning": stats,
              "retrain": retrain, "hand_review_sheets": sheets,
              "hand_review": "not yet measured (fill data/audit/audit_sheet.csv, then python -m veil.audit --score)"}
    (RESULTS_DIR / "label_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, r in retrain.items():
        m = r["test_original_labels"]
        print(f"{name:9s} n_train={r['n_train']:,}  test PR-AUC {m['pr_auc']:.4f}  F1 {m['f1']:.4f}")


if __name__ == "__main__":
    main()
