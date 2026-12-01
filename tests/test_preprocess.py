"""Tokeniser matches docs/tokenizer.md and the golden file shared with the JS tests."""

import json
from pathlib import Path

import pytest

from veil.preprocess import TOKENIZER_VERSION, analyze, compose, ngrams, normalise, tokenize

GOLDEN = Path(__file__).parent / "golden" / "tokenizer_cases.json"
CASES = json.loads(GOLDEN.read_text())["cases"]


def test_golden_file_matches_version():
    assert json.loads(GOLDEN.read_text())["tokenizer"] == TOKENIZER_VERSION


@pytest.mark.parametrize("case", CASES, ids=[repr(c["text"][:30]) for c in CASES])
def test_golden_case(case):
    text = compose(case["title"], case["body"])
    assert text == case["text"]
    assert tokenize(text) == case["tokens"]
    assert analyze(text) == case["ngrams"]


@pytest.mark.parametrize(
    ("title", "body", "tokens"),
    [
        ("", "He DIES at the end!", ["he", "dies", "at", "the", "end"]),
        ("Twist", "Don't watch: Bruce Willis is dead",
         ["twist", "dont", "watch", "bruce", "willis", "is", "dead"]),
        ("", "Café 2 the 10th", ["caf", "the", "10th"]),
        ("", "a I x", []),
    ],
)
def test_spec_examples(title, body, tokens):
    """The examples table in docs/tokenizer.md."""
    assert tokenize(compose(title, body)) == tokens


def test_compose_handles_missing_title():
    assert compose(None, "body") == "\nbody"
    assert compose("t", None) == "t\n"


def test_normalise_is_ascii_only():
    # Only A-Z change; the Kelvin sign U+212A and dotted capital I stay as they are.
    assert normalise("ÀBC \u0130 \u212a") == "Àbc \u0130 \u212a"
    assert normalise("don't Andy’s") == "dont andys"


def test_bigrams_follow_unigrams_and_cross_title_boundary():
    assert ngrams(["a1", "b2", "c3"]) == ["a1", "b2", "c3", "a1 b2", "b2 c3"]
    assert analyze(compose("Big twist", "he dies")) == [
        "big", "twist", "he", "dies", "big twist", "twist he", "he dies"]
