"""Explanations (M4).

Per review: the linear model's top phrases are the n-grams with the largest
coefficient x feature value (`LinearModel.score`), which the extension shows
after a reveal. No extra library is needed for that.

Globally: the strongest spoiler and non-spoiler n-grams, and a check that
XGBoost relies on similar features. XGBoost attributions are TreeSHAP values
computed by xgboost itself (`pred_contribs=True`), which is the same algorithm
as `shap.TreeExplainer` and avoids densifying 50,000 features through shap.

    python -m veil.explain          # writes docs/results/explanations.json
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import scipy.sparse as sp

from veil.export import CHAMPION_JSON
from veil.scoring import LinearModel
from veil.train import FEATURE_CACHE, PROJECT_ROOT, RESULTS_DIR, SEED


def explain(model: LinearModel, text: str, k: int = 3) -> list[str]:
    """Top k phrases that pushed this review's score up."""
    return model.score(text, k=k).top_phrases


def top_coefficients(model: LinearModel, k: int = 30) -> dict[str, list[dict[str, float | str]]]:
    coef = np.asarray(model.coef)
    order = np.argsort(coef)
    pick = lambda idx: [{"ngram": model.vocabulary[i], "coef": float(coef[i])} for i in idx]  # noqa: E731
    return {"spoiler": pick(order[::-1][:k]), "not_spoiler": pick(order[:k])}


def _lr_contributions(model: LinearModel, X: sp.csr_matrix) -> np.ndarray:
    """coef_j * x_j for each row (dense); X rows are already L2-normalised tf-idf."""
    return np.asarray(X.multiply(np.asarray(model.coef)[None, :]).todense())


def shap_agreement(n_rows: int = 1000, top_k: int = 50) -> dict[str, Any]:
    import xgboost as xgb
    from scipy.stats import spearmanr

    model = LinearModel.load(CHAMPION_JSON)
    booster = xgb.Booster()
    booster.load_model(PROJECT_ROOT / "models" / "xgb" / "model.ubj")
    X_test = sp.load_npz(FEATURE_CACHE / "X_test.npz").tocsr()
    rows = np.random.default_rng(SEED).choice(X_test.shape[0], size=n_rows, replace=False)
    X = X_test[np.sort(rows)]
    # Feature names in the cached matrix and the champion JSON must line up.
    vec_vocab = __import__("joblib").load(FEATURE_CACHE / "vectorizer.joblib").get_feature_names_out()
    if list(vec_vocab) != model.vocabulary:
        raise ValueError("cached features do not match the champion vocabulary")

    shap_vals = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]  # drop bias column
    lr_vals = _lr_contributions(model, X)

    xgb_imp = np.abs(shap_vals).mean(axis=0)
    lr_imp = np.abs(lr_vals).mean(axis=0)
    top_xgb = np.argsort(xgb_imp)[::-1][:top_k]
    top_lr = np.argsort(lr_imp)[::-1][:top_k]
    union = np.union1d(top_xgb, top_lr)
    rho = float(spearmanr(xgb_imp[union], lr_imp[union]).statistic)

    # Per review: do the two models' top-3 positive features overlap?
    overlaps = []
    for i in range(X.shape[0]):
        a = [j for j in np.argsort(lr_vals[i])[::-1][:3] if lr_vals[i, j] > 0]
        b = [j for j in np.argsort(shap_vals[i])[::-1][:3] if shap_vals[i, j] > 0]
        if a and b:
            overlaps.append(len(set(a) & set(b)) / 3)

    name = lambda idx: [model.vocabulary[j] for j in idx]  # noqa: E731
    return {
        "n_test_reviews": int(n_rows),
        "top_k": top_k,
        "global_overlap_at_k": float(len(set(top_xgb) & set(top_lr)) / top_k),
        "spearman_on_union_of_top_k": rho,
        "per_review_top3_overlap_mean": float(np.mean(overlaps)),
        "per_review_reviews_compared": len(overlaps),
        "lr_top_by_mean_abs_contribution": name(top_lr[:20]),
        "xgb_top_by_mean_abs_shap": name(top_xgb[:20]),
    }


def main() -> None:
    model = LinearModel.load(CHAMPION_JSON)
    out: dict[str, Any] = {"model_version": model.model_version, "top_coefficients": top_coefficients(model)}
    if (PROJECT_ROOT / "models" / "xgb" / "model.ubj").exists():
        out["lr_vs_xgb_shap"] = shap_agreement()
    else:
        out["lr_vs_xgb_shap"] = "not yet measured (run python -m veil.train xgb first)"
    path = RESULTS_DIR / "explanations.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    tc = out["top_coefficients"]
    print("spoiler:", ", ".join(d["ngram"] for d in tc["spoiler"][:20]))
    print("not spoiler:", ", ".join(d["ngram"] for d in tc["not_spoiler"][:20]))


if __name__ == "__main__":
    main()
