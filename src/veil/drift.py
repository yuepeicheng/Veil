"""Drift monitor (M10).

Compares a batch of incoming review texts with the training data on three
signals, each with the population stability index (PSI) over reference
quantile bins and a two-sample KS test against a stored reference sample:

- unseen rate: share of a review's n-grams that are not in the model vocabulary
- length: tokens per review
- score: the model's predicted spoiler probability

A signal alerts when PSI >= 0.2 (a common rule of thumb for a material shift).
The reference is built once from training reviews and committed
(models/champion/drift_reference.json), so CI can run the monitor without the
dataset.

    python -m veil.drift --build-reference         # needs the dataset
    python -m veil.drift texts.jsonl               # one {"text": ...} per line
    python -m veil.drift --demo                    # golden reviews vs a shifted copy (CI)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from veil.export import CHAMPION_JSON, GOLDEN_DIR
from veil.preprocess import analyze, tokenize
from veil.scoring import LinearModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE = PROJECT_ROOT / "models" / "champion" / "drift_reference.json"
REPORT = PROJECT_ROOT / "docs" / "results" / "drift_report.json"
PSI_ALERT = 0.2
N_BINS = 10
REF_SAMPLE = 2000
SIGNALS = ("unseen_rate", "length_tokens", "score")


@dataclass
class Signals:
    unseen_rate: np.ndarray
    length_tokens: np.ndarray
    score: np.ndarray


def compute_signals(model: LinearModel, texts: list[str]) -> Signals:
    vocab = set(model.vocabulary)
    unseen, length, score = [], [], []
    for text in texts:
        grams = analyze(text)
        unseen.append(sum(g not in vocab for g in grams) / len(grams) if grams else 1.0)
        length.append(len(tokenize(text)))
        score.append(model.predict_proba(text))
    return Signals(np.array(unseen), np.array(length, dtype=float), np.array(score))


def psi(reference: np.ndarray, current: np.ndarray, edges: np.ndarray) -> float:
    """Population stability index over fixed bin edges, with a small floor for empty bins."""
    ref = np.histogram(reference, bins=edges)[0] / len(reference)
    cur = np.histogram(current, bins=edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _edges(values: np.ndarray) -> np.ndarray:
    inner = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    return np.concatenate([[-np.inf], inner, [np.inf]])


def build_reference(n: int = REF_SAMPLE, seed: int = 42) -> dict[str, Any]:
    from veil.data import load_labelled

    model = LinearModel.load(CHAMPION_JSON)
    df = load_labelled()
    texts = df.loc[df["split"] == "train", "text"].sample(n, random_state=seed).tolist()
    s = compute_signals(model, texts)
    ref = {"model_version": model.model_version, "n": n, "source": "random training reviews, seed 42",
           "signals": {name: {"edges": _edges(getattr(s, name))[1:-1].tolist(),
                              "sample": np.round(getattr(s, name), 6).tolist()} for name in SIGNALS}}
    REFERENCE.write_text(json.dumps(ref, separators=(",", ":")))
    return ref


def check(texts: list[str], reference: dict[str, Any] | None = None) -> dict[str, Any]:
    reference = reference or json.loads(REFERENCE.read_text())
    model = LinearModel.load(CHAMPION_JSON)
    s = compute_signals(model, texts)
    out: dict[str, Any] = {"n": len(texts), "model_version": model.model_version, "psi_alert": PSI_ALERT,
                           "signals": {}}
    for name in SIGNALS:
        ref = np.array(reference["signals"][name]["sample"])
        edges = np.concatenate([[-np.inf], reference["signals"][name]["edges"], [np.inf]])
        cur = getattr(s, name)
        ks = ks_2samp(ref, cur)
        value = psi(ref, cur, edges)
        out["signals"][name] = {"psi": value, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                                "reference_mean": float(ref.mean()), "current_mean": float(cur.mean()),
                                "alert": value >= PSI_ALERT}
    out["alert"] = any(v["alert"] for v in out["signals"].values())
    return out


def shift(texts: list[str], seed: int = 0) -> list[str]:
    """A deliberately shifted copy: first third of each review, 40% of words replaced by junk."""
    rng = random.Random(seed)
    out = []
    for text in texts:
        words = text.split()[: max(1, len(text.split()) // 3)]
        words = [("".join(rng.choices("qxzjkvw", k=6)) if rng.random() < 0.4 else w) for w in words]
        out.append(" ".join(words))
    return out


def demo() -> dict[str, Any]:
    texts = [r["text"] for r in json.loads((GOLDEN_DIR / "reviews.json").read_text())["reviews"]]
    result = {
        "control (golden test reviews)": check(texts),
        "shifted (truncated + 40% junk words)": check(shift(texts)),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("texts", nargs="?", type=Path, help="JSONL file with a 'text' field per line")
    parser.add_argument("--build-reference", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.build_reference:
        ref = build_reference()
        print(f"wrote {REFERENCE.relative_to(PROJECT_ROOT)} ({ref['n']} reviews)")
        return
    if args.demo:
        result = demo()
        for name, r in result.items():
            flags = {k: f"PSI {v['psi']:.3f}{' ALERT' if v['alert'] else ''}" for k, v in r["signals"].items()}
            print(f"{name}: {flags}")
        control, shifted = result.values()
        if control["alert"] or not shifted["alert"]:
            sys.exit("drift demo failed: control should not alert and the shifted sample should")
        return
    if args.texts is None:
        parser.error("give a JSONL file, --demo, or --build-reference")
    texts = [json.loads(line)["text"] for line in args.texts.read_text().splitlines() if line.strip()]
    print(json.dumps(check(texts), indent=2))


if __name__ == "__main__":
    main()
