# Instructions for AI coding agents

Give agents one module per task. Module ids (M1–M13) refer to the project
blueprint; contracts live in `docs/`.

## Rules

1. Work on **one module per task** and do not touch others unless the task says so.
2. Write tests first or alongside the code. A module is done only when its "done" criteria pass.
3. Every Python function is type-hinted; `ruff` and tests must pass.
4. Never fabricate results. If a metric has not been measured, write "not yet measured".
5. Seed all randomness. Split by movie, never by review.
6. Keep the tokeniser spec in `docs/tokenizer.md`; any change updates Python, JavaScript, and the golden file together.
7. Never log review text on the server unless it arrived through `/feedback`.
8. No new dependencies without asking. No large files in git.
9. Record trade-offs in `docs/decisions.md` (what, why, alternatives).
10. State assumptions in the pull request instead of silently guessing.

## Contracts

| Contract | File |
| --- | --- |
| Tokeniser (`veil-tok-v1`) | `docs/tokenizer.md` |
| Exported model (`veil-linear-v1`) | `docs/model_format.md` |
| API | `docs/api.md` |
| IMDb DOM and selectors | `docs/imdb_dom.md`, `extension/selectors.json` |
| Golden files | `tests/golden/tokenizer_cases.json`, `tests/golden/reviews.json` |

## Commands

```bash
source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
ruff check .                     # lint
pytest                           # Python tests (data-dependent tests skip without the dataset)
node --test extension/tests/     # JS tests (no npm install needed for unit tests)
python -m veil.train             # train + evaluate, writes docs/results/ and models/
python -m veil.export --golden   # regenerate golden files from the champion
bash scripts/build_extension.sh  # dist/veil-extension.zip
```

## Understanding checkpoints

Agents can build scaffolding, CSS, test boilerplate, and CI YAML. The owner
should be able to write these by hand and defend every line:

- The TF-IDF and logistic-regression baseline and the evaluation script.
- The JavaScript scorer (tokenise, TF-IDF, dot product).
- The champion and challenger comparison logic.

After each module: explain it aloud in two minutes without looking, write three
lines in `docs/decisions.md`, and break something on purpose and fix it.

## Task card template

```
Task: <module id and name, for example M7 on-device inference>
Goal: <one sentence>
Inputs/interfaces: <function signatures, file paths>
Constraints: <latency, size, libraries, privacy>
Acceptance tests: <exact tests or outputs expected>
Out of scope: <what not to touch>
Deliver: code, tests, short note, measured results
```

## Definition of done

Code merged, CI green, benchmark and evaluation scripts run from a clean
checkout, results saved under `docs/results/`, README tables updated with
measured numbers.
