"""Reference scorer for exported `veil-linear-v1` models.

This is the Python twin of extension/scorer.js. It reads the same JSON file and
does the same arithmetic in the same order, without sklearn. The API serves
predictions with it, and the parity tests compare it to both sklearn (to prove
the export is faithful) and to the JavaScript (to prove the browser agrees).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veil.preprocess import TOKENIZER_VERSION, analyze

MODEL_FORMAT = "veil-linear-v1"


@dataclass(frozen=True)
class Score:
    probability: float
    top_phrases: list[str]


@dataclass
class LinearModel:
    vocabulary: list[str]
    idf: list[float]
    coef: list[float]
    intercept: float
    threshold: float
    model_version: str
    meta: dict[str, Any] = field(default_factory=dict)
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not (len(self.vocabulary) == len(self.idf) == len(self.coef)):
            raise ValueError("vocabulary, idf and coef must have equal length")
        self._index = {term: i for i, term in enumerate(self.vocabulary)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LinearModel:
        if payload.get("format") != MODEL_FORMAT:
            raise ValueError(f"unsupported model format {payload.get('format')!r}")
        if payload.get("tokenizer") != TOKENIZER_VERSION:
            raise ValueError(
                f"model tokenizer {payload.get('tokenizer')!r} != {TOKENIZER_VERSION}"
            )
        known = {"format", "tokenizer", "vocabulary", "idf", "coef", "intercept",
                 "threshold", "model_version"}
        return cls(
            vocabulary=list(payload["vocabulary"]),
            idf=[float(v) for v in payload["idf"]],
            coef=[float(v) for v in payload["coef"]],
            intercept=float(payload["intercept"]),
            threshold=float(payload["threshold"]),
            model_version=str(payload["model_version"]),
            meta={k: v for k, v in payload.items() if k not in known},
        )

    @classmethod
    def load(cls, path: Path | str) -> LinearModel:
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @property
    def n_features(self) -> int:
        return len(self.vocabulary)

    def _contributions(self, text: str) -> tuple[float, dict[int, float]]:
        """Return (logit, {feature index: coef * normalised tf-idf})."""
        counts = Counter(i for i in map(self._index.get, analyze(text)) if i is not None)
        if not counts:
            return self.intercept, {}
        # Sort by feature index so the summation order is defined (JS does the same).
        weights = {i: (1.0 + math.log(c)) * self.idf[i] for i, c in sorted(counts.items())}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        contribs = {i: self.coef[i] * (w / norm) for i, w in weights.items()}
        logit = self.intercept
        for value in contribs.values():
            logit += value
        return logit, contribs

    def predict_proba(self, text: str) -> float:
        logit, _ = self._contributions(text)
        return _sigmoid(logit)

    def score(self, text: str, k: int = 3) -> Score:
        """Probability plus the k n-grams that pushed the score up the most."""
        logit, contribs = self._contributions(text)
        positive = [(v, self.vocabulary[i]) for i, v in contribs.items() if v > 0]
        positive.sort(key=lambda pair: (-pair[0], pair[1]))
        return Score(probability=_sigmoid(logit), top_phrases=[t for _, t in positive[:k]])


def _sigmoid(z: float) -> float:
    # Two branches so neither exp() can overflow.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)
