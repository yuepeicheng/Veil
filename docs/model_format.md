# Exported model format (`veil-linear-v1`)

One JSON file holds everything needed to score a review: the vocabulary, IDF
weights, logistic-regression coefficients, intercept, and the decision
threshold chosen on the validation set. It is produced by
`veil.export.pipeline_to_dict` and read by:

- `extension/scorer.js` (on-device scoring in the browser)
- `veil.scoring.LinearModel` (Python reference scorer, used by the API)

Copies: `models/champion/model.json` (source of truth) and
`extension/model/model.json` (shipped inside the extension; must be identical).

## Fields

| Field | Type | Meaning |
| --- | --- | --- |
| `format` | string | Always `"veil-linear-v1"`. Readers must reject anything else. |
| `tokenizer` | string | Tokeniser spec version, `"veil-tok-v1"` (see `docs/tokenizer.md`). Readers must reject a mismatch. |
| `model_version` | string | Identifier shown by `/version` and the popup, e.g. `"lr-2026-11-28-a1b2c3"`. |
| `created` | string | UTC ISO-8601 timestamp. |
| `threshold` | number | Default decision threshold. `probability >= threshold` means blur. |
| `intercept` | number | Logistic-regression bias `b`. |
| `n_features` | integer | Length of the three arrays below. |
| `vocabulary` | string[] | N-gram for feature `j`. Unigrams and bigrams (`"he dies"`). |
| `idf` | number[] | IDF weight for feature `j`. |
| `coef` | number[] | Coefficient for feature `j`. |
| `meta` | object, optional | Training details and metrics. Informational only. |

## Scoring algorithm

```
grams   = analyze(compose(title, body))           # docs/tokenizer.md
counts  = count of each gram that is in vocabulary, keyed by feature index j
if counts is empty:
    logit = intercept
else:
    for j in ascending order:  w_j = (1 + ln(counts[j])) * idf[j]
    norm  = sqrt(sum of w_j^2, ascending j)
    c_j   = coef[j] * (w_j / norm)                 # per-feature contribution
    logit = intercept + sum of c_j, ascending j
probability = sigmoid(logit)
              (z >= 0: 1 / (1 + exp(-z));  z < 0: exp(z) / (1 + exp(z)))
top_phrases = up to 3 vocabulary terms with c_j > 0,
              sorted by c_j descending, ties by term ascending
```

Summing in ascending feature order keeps Python and JavaScript within a few ULPs
of each other. The parity tolerance is `1e-6` on probabilities.

## Precision

`idf`, `coef`, and `intercept` are rounded to 7 significant digits. The rounding
is applied to the sklearn model before evaluation (`veil.export.round_pipeline`),
so reported metrics describe the shipped weights.
