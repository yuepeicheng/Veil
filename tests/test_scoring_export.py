"""Export fidelity: sklearn pipeline == exported JSON == golden probabilities."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from veil.export import pipeline_to_dict, round_pipeline, verify_export, write_model
from veil.features import build_linear_pipeline
from veil.scoring import MODEL_FORMAT, LinearModel

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "reviews.json"
CHAMPION = ROOT / "models" / "champion" / "model.json"
SHIPPED = ROOT / "extension" / "model" / "model.json"

SPOILERS = [
    "the twist is he was dead all along",
    "she dies at the end and the killer is her brother",
    "in the ending the hero dies saving everyone",
    "spoiler the villain turns out to be his father",
    "he was a ghost the whole time and dies again",
    "the final scene reveals the killer was the narrator",
]
CLEAN = [
    "great acting and a beautiful score",
    "i loved the cinematography and the music",
    "a fun movie to watch with friends",
    "the performances were strong and the pacing good",
    "beautiful visuals and a lovely soundtrack",
    "worth watching for the cast alone",
]


@pytest.fixture(scope="module")
def tiny_pipeline():
    texts = SPOILERS + CLEAN
    labels = np.array([1] * len(SPOILERS) + [0] * len(CLEAN))
    pipe = build_linear_pipeline(max_features=200, min_df=1)
    pipe.fit(texts, labels)
    return round_pipeline(pipe)


def test_export_round_trip_matches_sklearn(tiny_pipeline, tmp_path):
    payload = pipeline_to_dict(tiny_pipeline, threshold=0.5, model_version="test-1")
    path = write_model(payload, tmp_path / "m.json")
    model = LinearModel.load(path)
    probe = SPOILERS + CLEAN + ["unseen words only zzz", "", "he dies dies dies", "Great ACTING!"]
    assert verify_export(tiny_pipeline, model, probe, tol=1e-12) <= 1e-12


def test_empty_text_scores_intercept(tiny_pipeline):
    model = LinearModel.from_dict(pipeline_to_dict(tiny_pipeline, 0.5, "t"))
    expected = 1 / (1 + math.exp(-model.intercept))
    assert model.predict_proba("") == pytest.approx(expected, abs=1e-15)
    assert model.score("qqq zzz").top_phrases == []


def test_top_phrases_are_spoilery(tiny_pipeline):
    model = LinearModel.from_dict(pipeline_to_dict(tiny_pipeline, 0.5, "t"))
    s = model.score("i think he dies at the end")
    assert len(s.top_phrases) <= 3
    assert "dies" in s.top_phrases


@pytest.mark.parametrize(
    ("field", "value"),
    [("format", "other-v9"), ("tokenizer", "veil-tok-v0")],
)
def test_rejects_wrong_format_or_tokenizer(tiny_pipeline, field, value):
    payload = pipeline_to_dict(tiny_pipeline, 0.5, "t")
    payload[field] = value
    with pytest.raises(ValueError):
        LinearModel.from_dict(payload)


def test_rejects_mismatched_arrays(tiny_pipeline):
    payload = pipeline_to_dict(tiny_pipeline, 0.5, "t")
    payload["coef"] = payload["coef"][:-1]
    with pytest.raises(ValueError):
        LinearModel.from_dict(payload)


def test_shipped_model_is_the_champion():
    assert SHIPPED.read_bytes() == CHAMPION.read_bytes()
    assert json.loads(CHAMPION.read_text())["format"] == MODEL_FORMAT


def test_golden_reviews_match_python_reference():
    """Golden probabilities were written from sklearn; the JSON scorer must agree."""
    golden = json.loads(GOLDEN.read_text())
    model = LinearModel.load(CHAMPION)
    assert golden["model_version"] == model.model_version, (
        "golden files are stale; run python -m veil.export --golden")
    for review in golden["reviews"]:
        s = model.score(review["text"])
        assert abs(s.probability - review["probability"]) <= 1e-9
        assert s.top_phrases == review["top_phrases"]
