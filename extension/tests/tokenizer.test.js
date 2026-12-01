// Every case in tests/golden/tokenizer_cases.json must tokenise exactly as the
// Python reference did when the golden file was written.
import assert from "node:assert/strict";
import { test } from "node:test";

import { analyze, compose, ngrams, normalise, tokenize, TOKENIZER_VERSION } from "../scorer.js";
import { GOLDEN_TOKENIZER, readJson } from "./helpers.js";

const golden = readJson(GOLDEN_TOKENIZER);

test("golden tokenizer file is for this tokenizer version", () => {
  assert.equal(golden.tokenizer, TOKENIZER_VERSION);
  assert.ok(Array.isArray(golden.cases) && golden.cases.length > 0, "golden file has no cases");
});

for (const [i, c] of golden.cases.entries()) {
  test(`golden case ${i}: ${JSON.stringify(c.text).slice(0, 50)}`, () => {
    assert.equal(compose(c.title, c.body), c.text, "compose(title, body)");
    const tokens = tokenize(c.text);
    assert.deepEqual(tokens, c.tokens, "tokens");
    assert.deepEqual(ngrams(tokens), c.ngrams, "ngrams");
    assert.deepEqual(analyze(c.text), c.ngrams, "analyze");
  });
}

test("normalise lowercases A-Z only and drops both apostrophes", () => {
  assert.equal(normalise("Don't ÀB’c İ"), "dont Àbc İ");
});

test("compose treats a missing title as empty", () => {
  assert.equal(compose(null, "body"), "\nbody");
  assert.equal(compose(undefined, undefined), "\n");
});
