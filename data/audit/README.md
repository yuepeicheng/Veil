# Hand-review sheets

Two spreadsheets that only a person can finish. Open them in any spreadsheet
app, fill the empty column, save as CSV with the same name.

## 1. Label audit: `audit_sheet.csv` (M9)

500 reviews, shuffled and **blinded**: the sheet does not show the dataset label
or whether cleanlab flagged the review, so neither can bias you.

| Group (hidden, in `audit_key.csv`) | Count | Purpose |
| --- | --- | --- |
| `train_flagged` | 200 | Uniform sample of the 96,723 training reviews cleanlab flagged. Error rate here = how often a flag is right. |
| `train_control` | 100 | Uniform sample of unflagged training reviews. Error rate here = noise cleanlab missed. |
| `test_random` | 200 | Uniform sample of the test split. Becomes the hand-verified test subset. |

Fill `your_label` with one of:

- `spoiler`: reading it would spoil a plot point a first-time viewer would not want to know (deaths, twists, the ending, the identity of a villain, who survives).
- `not`: no such reveal. Discussing the premise, the trailer's content, acting, or saying "the ending is great" without saying what happens is `not`.
- `unsure`: you cannot tell without having seen the film.

Write the rule you actually used in `notes` the first few times, and keep it
consistent. Then:

```bash
python -m veil.audit --score     # writes docs/results/label_audit_hand.json
```

Do not open `audit_key.csv` until you have finished.

## 2. Error analysis: `error_sample.csv` (M3)

100 validation-set mistakes of the shipped model: 50 false positives (blurred,
labelled not spoiler) and 50 false negatives (missed, labelled spoiler). Fill
`category` with one of:

`implied_spoiler`, `sarcasm`, `vague_twist`, `title_or_name_only`,
`label_wrong`, `general_ending_talk`, `other`

```bash
python -m veil.audit --score-errors   # writes docs/results/error_analysis.json
```
