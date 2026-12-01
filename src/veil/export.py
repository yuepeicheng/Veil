"""Export a fitted TF-IDF + logistic regression pipeline for the browser (M7).

Output format `veil-linear-v1` is documented in docs/model_format.md. The
exported file is the single artifact used by the extension, the API, and the
parity tests.

Usage:
    python -m veil.export --golden      # regenerate tests/golden/ from the champion
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from veil.preprocess import TOKENIZER_VERSION, analyze, compose, tokenize
from veil.scoring import MODEL_FORMAT, LinearModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHAMPION_JSON = PROJECT_ROOT / "models" / "champion" / "model.json"
EXTENSION_MODEL = PROJECT_ROOT / "extension" / "model" / "model.json"
GOLDEN_DIR = PROJECT_ROOT / "tests" / "golden"

# Significant digits kept for idf and coefficients. The rounding is applied to
# the sklearn model itself (round_pipeline) before evaluation, so the numbers we
# report are the numbers of the model we ship.
SIG_DIGITS = 7


def _round_sig(values: np.ndarray, sig: int) -> np.ndarray:
    return np.array([float(f"{v:.{sig}g}") for v in values], dtype=np.float64)


def round_pipeline(pipe: Pipeline, sig: int = SIG_DIGITS) -> Pipeline:
    """Round idf, coefficients and intercept in place to `sig` significant digits."""
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    tfidf.idf_ = _round_sig(tfidf.idf_, sig)
    clf.coef_ = _round_sig(clf.coef_.ravel(), sig).reshape(1, -1)
    clf.intercept_ = _round_sig(clf.intercept_, sig)
    return pipe


def pipeline_to_dict(
    pipe: Pipeline, threshold: float, model_version: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    if tfidf.analyzer is not analyze:
        raise ValueError("pipeline must use veil.preprocess.analyze as its analyzer")
    if not (tfidf.sublinear_tf and tfidf.norm == "l2" and tfidf.use_idf):
        raise ValueError("export expects sublinear_tf=True, norm='l2', use_idf=True")
    vocab = tfidf.get_feature_names_out().tolist()
    payload: dict[str, Any] = {
        "format": MODEL_FORMAT,
        "tokenizer": TOKENIZER_VERSION,
        "model_version": model_version,
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "threshold": float(threshold),
        "intercept": float(clf.intercept_[0]),
        "n_features": len(vocab),
        "vocabulary": vocab,
        "idf": [float(v) for v in tfidf.idf_],
        "coef": [float(v) for v in clf.coef_.ravel()],
    }
    if extra:
        payload["meta"] = extra
    return payload


def write_model(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Compact separators: the file ships inside the extension.
    path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=True))
    return path


def verify_export(pipe: Pipeline, model: LinearModel, texts: list[str], tol: float = 1e-9) -> float:
    """Max |sklearn - reference scorer| over `texts`. Raises if above tol."""
    sk = pipe.predict_proba(texts)[:, 1]
    ref = np.array([model.predict_proba(t) for t in texts])
    worst = float(np.max(np.abs(sk - ref))) if len(texts) else 0.0
    if worst > tol:
        raise AssertionError(f"export mismatch: max diff {worst:.3g} > {tol}")
    return worst


# ---------------------------------------------------------------------------
# Golden files
# ---------------------------------------------------------------------------

TOKENIZER_CASES: list[tuple[str, str]] = [
    ("", "He DIES at the end!"),
    ("Twist", "Don't watch: Bruce Willis is dead"),
    ("", "Café 2 the 10th"),
    ("", "a I x"),
    ("", ""),
    ("Title Only", ""),
    ("", "Andy\u2019s escape... through the SEWER pipe"),
    ("", "rock'n'roll -- it's the 1990s; 4:3 aspect"),
    ("", "ÀÉÎÕÜ àéîõü ß ﬁ İstanbul Ωmega"),
    ("", "emoji 🎬🍿 spoilers 😱 here"),
    ("", "tabs\tand\nnewlines\r\nand\u00a0nbsp\u2003em-space"),
    ("", "under_score snake_case_name hyphen-ated"),
    ("", "MiXeD CaSe WoRdS AND NUMBERS 007 x2 3d"),
    ("", "''''''"),
    ("", "o'clock O\u2019Neil ’twas"),
    ("", "    leading and trailing spaces    "),
    ("", "<br/><br/>html tags &amp; entities&nbsp;remain text"),
    ("", "repeat repeat repeat repeat"),
    ("", "ｆｕｌｌｗｉｄｔｈ ＡＢＣ"),
    ("", "Kelvin \u212a sign and long s \u017f"),
]


def build_tokenizer_cases() -> list[dict[str, Any]]:
    return [
        {"title": t, "body": b, "text": compose(t, b), "tokens": tokenize(compose(t, b)),
         "ngrams": analyze(compose(t, b))}
        for t, b in TOKENIZER_CASES
    ]


def build_golden_reviews(pipe: Pipeline, model: LinearModel, texts: list[str]) -> list[dict[str, Any]]:
    sk = pipe.predict_proba(texts)[:, 1]
    out = []
    for text, p in zip(texts, sk, strict=True):
        s = model.score(text)
        out.append({"text": text, "tokens": tokenize(text), "probability": float(p),
                    "top_phrases": s.top_phrases})
    return out


def write_golden(pipe: Pipeline, model: LinearModel, texts: list[str], golden_dir: Path = GOLDEN_DIR) -> None:
    golden_dir.mkdir(parents=True, exist_ok=True)
    (golden_dir / "tokenizer_cases.json").write_text(
        json.dumps({"tokenizer": TOKENIZER_VERSION, "cases": build_tokenizer_cases()},
                   ensure_ascii=False, indent=1)
    )
    (golden_dir / "reviews.json").write_text(
        json.dumps({"tokenizer": TOKENIZER_VERSION, "model_version": model.model_version,
                    "reviews": build_golden_reviews(pipe, model, texts)},
                   ensure_ascii=False, indent=1)
    )


def golden_sample_texts(n: int = 100, seed: int = 7) -> list[str]:
    """n test-split reviews, half spoilers, chosen with a fixed seed."""
    from veil.data import load_labelled

    df = load_labelled()
    test = df[df["split"] == "test"]
    half = n // 2
    picks = [
        test[test["label"] == 1].sample(half, random_state=seed),
        test[test["label"] == 0].sample(n - half, random_state=seed),
    ]
    import pandas as pd

    return pd.concat(picks).sample(frac=1.0, random_state=seed)["text"].tolist()


def main() -> None:
    import joblib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", action="store_true", help="regenerate tests/golden from the champion")
    parser.add_argument(
        "--pipeline", type=Path, default=PROJECT_ROOT / "models" / "champion" / "pipeline.joblib"
    )
    args = parser.parse_args()
    if args.golden:
        pipe = joblib.load(args.pipeline)
        model = LinearModel.load(CHAMPION_JSON)
        texts = golden_sample_texts()
        worst = verify_export(pipe, model, texts)
        write_golden(pipe, model, texts)
        print(f"golden files written to {GOLDEN_DIR} (sklearn vs reference max diff {worst:.2e})")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
