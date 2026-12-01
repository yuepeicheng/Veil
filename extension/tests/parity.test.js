// JS/Python parity on tests/golden/reviews.json.
//
// Loads extension/model/model.json by default; VEIL_MODEL_PATH overrides it.
// The golden probabilities belong to one specific model, so the first check is
// that the model under test is that model.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { createScorer, tokenize } from "../scorer.js";
import { CHAMPION_MODEL, GOLDEN_REVIEWS, MODEL_PATH, readJson, SHIPPED_MODEL } from "./helpers.js";

const TOLERANCE = 1e-6; // docs/model_format.md

test(`parity with golden reviews (model: ${MODEL_PATH})`, (t) => {
  const golden = readJson(GOLDEN_REVIEWS);
  const model = readJson(MODEL_PATH);
  assert.equal(
    model.model_version,
    golden.model_version,
    `model_version ${JSON.stringify(model.model_version)} != golden ${JSON.stringify(golden.model_version)}: ` +
      "golden files are stale; run python -m veil.export --golden",
  );
  assert.ok(Array.isArray(golden.reviews) && golden.reviews.length > 0, "golden file has no reviews");

  const scorer = createScorer(model);
  let maxDiff = 0;
  for (const [i, review] of golden.reviews.entries()) {
    if (review.tokens !== undefined) {
      assert.deepEqual(tokenize(review.text), review.tokens, `review ${i}: tokens`);
    }
    const { probability, topPhrases } = scorer.score(review.text);
    const diff = Math.abs(probability - review.probability);
    maxDiff = Math.max(maxDiff, diff);
    assert.ok(
      diff <= TOLERANCE,
      `review ${i}: |${probability} - ${review.probability}| = ${diff} > ${TOLERANCE}`,
    );
    assert.deepEqual(topPhrases, review.top_phrases, `review ${i}: top phrases`);
  }
  t.diagnostic(`${golden.reviews.length} reviews, max |JS - Python| = ${maxDiff}`);
});

test(
  "shipped model is byte-identical to the champion",
  { skip: process.env.VEIL_MODEL_PATH ? "VEIL_MODEL_PATH is set" : false },
  () => {
    const shipped = readFileSync(SHIPPED_MODEL);
    const champion = readFileSync(CHAMPION_MODEL);
    assert.ok(
      shipped.equals(champion),
      "extension/model/model.json differs from models/champion/model.json; copy the champion into the extension",
    );
  },
);
