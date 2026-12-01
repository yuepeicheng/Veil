# Decisions

Each entry: what was decided, why, and the alternatives considered.

## D1. ASCII-only tokeniser (2026-11-28)

- **What:** lowercase A–Z only, delete `'` and `’`, tokens are `[a-z0-9]{2,}`. Spec in `docs/tokenizer.md`.
- **Why:** the tokeniser runs in Python and in V8. `str.lower()` and `toLowerCase()` follow Unicode tables that can differ by version, and `\w` means different things in Python `re` and JS regex. ASCII rules are exact in both. The dataset is English, so the cost is small (`café` becomes `caf`).
- **Alternatives:** sklearn's default `(?u)\b\w\w+\b` (not reproducible exactly in JS); a shared WASM tokeniser (heavy for a 5-rule spec).

## D2. Title and body scored together (2026-11-28)

- **What:** model input is `title + "\n" + body`.
- **Why:** both are visible on the page, and titles like "Shocking twist" carry signal. The extension can read both from each card.
- **Alternatives:** body only (simpler extraction, loses signal); separate feature spaces for title and body (doubles model size).

## D3. Score in the background service worker, not a page Web Worker (2026-11-28)

- **What:** `extension/scorer.js` runs inside the MV3 background service worker. The content script sends review text with `chrome.runtime.sendMessage` and gets probabilities back.
- **Why:** the blueprint asks for a Web Worker so the page never freezes. A content script cannot start a Worker from a `chrome-extension://` URL on an `https://www.imdb.com` page (cross-origin worker scripts are blocked), and a `blob:` worker depends on IMDb's CSP. The service worker already runs off the page's main thread, so it meets the goal without either problem. Text never leaves the browser.
- **Alternatives:** blob-URL worker (CSP-fragile); offscreen document hosting a Worker (extra permission and moving parts); scoring in the content script (blocks the page's main thread while the model JSON parses).

## D4. Frozen movie-level split (2026-11-28)

- **What:** movies are shuffled with seed 42 and split 80/10/10 by movie into train/val/test. The assignment is committed in `data/splits/movie_split_v1.csv`.
- **Why:** reviews of one film share character names and plot words, so a review-level split leaks. Committing the file freezes the test set for champion/challenger comparisons.
- **Alternatives:** `GroupShuffleSplit` recomputed each run (silently changes if the dataset or sklearn changes); stratifying movies by spoiler rate (not needed; the three splits come out at 26.4%, 26.4%, 25.7% spoilers).

## D5. Rounded weights, evaluated as shipped (2026-11-28)

- **What:** IDF and coefficients are rounded to 7 significant digits before evaluation and export.
- **Why:** smaller JSON, and the metrics we report are those of the exact weights the extension runs.
- **Alternatives:** full float64 repr (larger file, no measurable accuracy gain); float32 typed-array binary (smaller, but harder to inspect and diff).

## D6. API rejects strictly and never echoes input (2026-11-29)

- **What:** request models use `extra="forbid"` and `strict=True`; the 422 handler returns field locations and messages but drops the submitted values.
- **Why:** FastAPI's default 422 body echoes the input, so a rejected 20,000-character review would be sent back and could land in logs. Strict types stop `"yes"` or `1` being read as a boolean label in the feedback store.
- **Alternatives:** default handler (leaks text); lenient coercion (silently stores wrong labels).

## D7. Corrections are local-first; the server is opt-in (2026-11-29)

- **What:** "Not a spoiler?" and "Spoiler?" clicks are stored in `chrome.storage.local` (capped at 200) unless the user turns on "Send corrections" in the popup and sets an https API URL. Only then does the background worker POST to `/feedback`.
- **Why:** the privacy promise is that text leaves the browser only on an explicit, opted-in action. A click alone is not consent to upload.
- **Alternatives:** always send on click (simpler, weaker privacy); never send (no retraining data).

## D8. Top phrases appear only after Reveal (2026-11-29)

- **What:** the "Flagged for: …" explanation is shown after the user reveals a review, not on the blur overlay.
- **Why:** the top phrases are often the spoiler itself ("he dies", "the killer").
- **Alternatives:** tooltip on the overlay (spoils the review); no explanation (less trust, harder to report errors).

## D9. Fail open after 5 s, blur late if the score arrives (2026-11-29)

- **What:** reviews are hidden while pending. If scoring fails or takes over 5 s, they are shown and a console warning is logged. If the score arrives later, spoilers are blurred then.
- **Why:** a bug must never hide IMDb text permanently. On the live-site canary, one cold start under heavy CPU load (load average ~35 from training jobs) exceeded 5 s; a late blur still protects the rest of the review.
- **Alternatives:** wait indefinitely (page can stay hidden forever); longer timeout (more visible delay on every failure).

## D10. JS tests use `node:test` with zero npm dependencies (2026-11-29)

- **What:** extension tests use Node's built-in runner; content-script DOM behaviour is checked in a real Chrome (fixture page and the live-site canary `scripts/e2e_imdb.py`), not jsdom.
- **Why:** AGENTS.md rule 8 (no new dependencies), and jsdom does not reproduce IMDb's layout, CSS filters, or MV3 messaging anyway. `extension/tests/index.js` exists because Node 21+ treats `node --test <dir>` as a module path.
- **Alternatives:** vitest + jsdom (two dependencies, still not a real browser); Puppeteer in CI (IMDb blocks headless browsers, so it could only test the fixture).

## D11. Logistic regression C = 0.5, threshold = max validation F1 (2026-11-29)

- **What:** C swept over {0.25, 0.5, 1, 2, 4}; 0.5 had the best validation PR-AUC (0.581). Threshold 0.502 maximises validation F1.
- **Why:** PR-AUC picks the ranking; F1 picks one operating point. Users can move the threshold in the popup.
- **Alternatives:** a cost-weighted threshold (needs a stated cost of a missed spoiler vs a needless blur; F1 treats them equally); Platt recalibration so scores read as probabilities (ECE is 0.166; worth doing if the popup ever shows a percentage).

## D12. Label cleaning is not adopted yet (2026-11-29)

- **What:** the champion trains on all training labels, including the 21% cleanlab flags.
- **Why:** dropping flagged reviews lowered F1 on the original test labels (0.566 to 0.558), and dropping only the top 1% changed nothing (0.566). Those labels are as noisy as the training labels, so this test cannot reward cleaning. The decision waits on the hand-verified test subset.
- **Alternatives:** adopt cleaning now (unsupported by any measurement); relabel flagged reviews instead of dropping them (needs the hand audit first).

## D13. Retraining keeps the champion's vocabulary (2026-11-29)

- **What:** a challenger reuses the champion's TF-IDF vocabulary and C; only the training rows change (original training split plus usable feedback). Feedback that matches a validation or test review is dropped.
- **Why:** model size and latency stay fixed, so the comparison isolates the effect of the new labels, and the exam cannot leak into training.
- **Alternatives:** refit the vocabulary every time (new words, but size and latency drift and comparisons mix two changes); a full `python -m veil.train` run remains the way to refresh the vocabulary.

## D14. XGBoost settings chosen for laptop run time (2026-11-29)

- **What:** depth 6, learning rate 0.2, `colsample_bytree` 0.3, `max_bin` 32, early stopping after 30 rounds without improvement, on the same 50k TF-IDF features.
- **Why:** the first attempt (learning rate 0.1, `colsample` 0.5, 64 bins) ran 20 minutes without reaching round 100 on 456k x 50k sparse rows. XGBoost is a comparison model here, not a shipping candidate.
- **Alternatives:** feature selection to ~5k terms before XGBoost (faster, but no longer "the same features"); a GPU notebook.

## D15. Ship the linear model, not XGBoost (2026-11-29)

- **What:** the on-device model is TF-IDF + logistic regression.
- **Why:** on the frozen test set, XGBoost on the same features scored PR-AUC 0.597 and F1 0.556, against 0.599 and 0.566 for the linear model. The bootstrap intervals overlap, so neither is clearly better, and the linear model is about 3x faster per review in Python. It is also a dot product that is easy to reproduce exactly in JavaScript. XGBoost took 79 minutes to train (under shared load) against about 1 minute.
- **Alternatives:** ship XGBoost through a JS tree evaluator or ONNX (more code and size for no measured gain); wait for the DistilBERT numbers before deciding (the notebook is ready, but the shipping decision does not depend on it unless it wins by a wide margin).
