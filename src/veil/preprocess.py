"""Text cleaning and tokenisation, implementing docs/tokenizer.md (veil-tok-v1).

The JavaScript twin lives in extension/scorer.js. Change both together, and
regenerate tests/golden/ with `python -m veil.export --golden`.
"""

from __future__ import annotations

import re

TOKENIZER_VERSION = "veil-tok-v1"

# A-Z -> a-z, nothing else. str.lower() would also fold non-ASCII letters, and
# its Unicode tables can differ from V8's.
_ASCII_LOWER = str.maketrans({chr(c): chr(c + 32) for c in range(ord("A"), ord("Z") + 1)})
_APOSTROPHES = str.maketrans({"'": None, "\u2019": None})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
MIN_TOKEN_LEN = 2


def compose(title: str | None, body: str | None) -> str:
    """Join a review title and body the same way the extension does."""
    return (title or "") + "\n" + (body or "")


def normalise(text: str) -> str:
    """Steps 2 and 3 of the spec: ASCII lowercase, then drop apostrophes."""
    return text.translate(_ASCII_LOWER).translate(_APOSTROPHES)


def tokenize(text: str) -> list[str]:
    """Step 4: maximal [a-z0-9] runs of length >= 2."""
    return [t for t in _TOKEN_RE.findall(normalise(text)) if len(t) >= MIN_TOKEN_LEN]


def ngrams(tokens: list[str]) -> list[str]:
    """Step 5: unigrams, then bigrams joined by a single space."""
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)]


def analyze(text: str) -> list[str]:
    """Text to the full list of n-gram features (with repeats)."""
    return ngrams(tokenize(text))
