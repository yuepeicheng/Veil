# Veil tokeniser spec (`veil-tok-v1`)

The tokeniser runs twice: in Python at training time (`src/veil/preprocess.py`)
and in JavaScript in the browser (`extension/scorer.js`). If the two disagree,
the extension scores different features from the ones the model was trained on
(train/serve skew). This file is the single source of truth. Any change must
update Python, JavaScript, and `tests/golden/` in the same commit, and bump the
version string.

The rules are deliberately ASCII-only, so both languages can implement them with
exact character-level rules instead of relying on Unicode tables that may differ
between Python and V8 versions.

## 1. Compose the input

A review has a title (IMDb calls it the summary) and a body.

```
text = title + "\n" + body
```

If there is no title, use the empty string, so the text starts with `"\n"`.

## 2. Lowercase ASCII only

Map `A`–`Z` (U+0041–U+005A) to `a`–`z`. Leave every other character unchanged.
Do not use `str.lower()` or `String.prototype.toLowerCase()`, which also fold
non-ASCII letters.

## 3. Remove apostrophes

Delete every U+0027 (`'`) and U+2019 (`’`). This joins contractions and
possessives: `don't` becomes `dont`, `Andy’s` becomes `andys`.

## 4. Split into tokens

A token is a maximal run of characters in `[a-z0-9]`. Every other character
(spaces, punctuation, non-ASCII letters, emoji) is a separator.

Drop tokens shorter than 2 characters.

## 5. Build n-grams

Features are unigrams followed by bigrams. A bigram is two consecutive tokens
joined by one space (`"he dies"`). Bigrams are formed across the title/body
boundary, because the boundary is only a separator.

Order: all unigrams in token order, then all bigrams in token order. (Order
does not affect the score, but the golden file records it.)

## 6. TF-IDF (for reference; part of `veil-linear-v1`)

For each n-gram in the model vocabulary:

```
tf    = 1 + ln(count)        # sublinear term frequency, count >= 1
x_j   = tf * idf_j
x     = x / ||x||_2          # skip if the norm is 0 (no known n-grams)
```

N-grams not in the vocabulary are ignored before normalisation.

## Examples

| Input (title, body) | Tokens |
| --- | --- |
| `("", "He DIES at the end!")` | `he`, `dies`, `at`, `the`, `end` |
| `("Twist", "Don't watch: Bruce Willis is dead")` | `twist`, `dont`, `watch`, `bruce`, `willis`, `is`, `dead` |
| `("", "Café 2 the 10th")` | `caf`, `the`, `10th` |
| `("", "a I x")` | *(none; all shorter than 2)* |

Full cases live in `tests/golden/tokenizer_cases.json`.
