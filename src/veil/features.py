"""The TF-IDF feature pipeline (M2).

The vectoriser takes `veil.preprocess.analyze` as its analyzer, so sklearn never
applies its own lowercasing or token regex. Everything that turns text into
n-grams is in preprocess.py, which is the part the JavaScript has to copy.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from veil.preprocess import analyze

DEFAULT_MAX_FEATURES = 50_000
DEFAULT_MIN_DF = 5


def build_vectorizer(
    max_features: int = DEFAULT_MAX_FEATURES, min_df: int = DEFAULT_MIN_DF
) -> TfidfVectorizer:
    """TF-IDF over unigrams and bigrams, sublinear tf, L2 norm (docs/tokenizer.md §6)."""
    return TfidfVectorizer(
        analyzer=analyze,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        norm="l2",
        smooth_idf=True,
    )


def build_linear_pipeline(
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: int = DEFAULT_MIN_DF,
    C: float = 1.0,
    seed: int = 42,
) -> Pipeline:
    """TF-IDF + class-weighted logistic regression: the on-device model."""
    return Pipeline(
        [
            ("tfidf", build_vectorizer(max_features=max_features, min_df=min_df)),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=seed,
                ),
            ),
        ]
    )
