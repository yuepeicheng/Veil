import assert from "node:assert/strict";
import { test } from "node:test";

import { analyze, createScorer, MODEL_FORMAT, TOKENIZER_VERSION } from "../scorer.js";
import { MODEL_PATH, readJson } from "./helpers.js";

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

// A hand-built model small enough to score on paper.
function tinyModel(overrides = {}) {
  return {
    format: MODEL_FORMAT,
    tokenizer: TOKENIZER_VERSION,
    model_version: "tiny-1",
    created: "2026-11-28T00:00:00Z",
    threshold: 0.5,
    intercept: -0.5,
    n_features: 3,
    vocabulary: ["dies", "end", "the end"],
    idf: [2.0, 1.5, 3.0],
    coef: [1.2, -0.4, 0.8],
    ...overrides,
  };
}

test("tiny model: hand-computed probability and top phrases", () => {
  // "He dies at the end. He dies." -> tokens he dies at the end he dies
  // known n-grams: dies x2, end x1, "the end" x1
  //   w_dies    = (1 + ln 2) * 2.0 = 3.386294361119891
  //   w_end     = (1 + ln 1) * 1.5 = 1.5
  //   w_the_end = (1 + ln 1) * 3.0 = 3.0
  //   norm      = sqrt(3.38629^2 + 1.5^2 + 3^2) = 4.766234310244553
  //   c         = [1.2 * 3.38629 / norm, -0.4 * 1.5 / norm, 0.8 * 3 / norm]
  //             = [0.8525710170416214, -0.12588554421471873, 0.5035421768588749]
  //   logit     = -0.5 + sum(c) = 0.7302276496857776
  //   p         = 1 / (1 + e^-0.73023) = 0.674855226750761
  const scorer = createScorer(tinyModel());
  const { probability, topPhrases } = scorer.score("\nHe dies at the end. He dies.");
  assert.ok(Math.abs(probability - 0.674855226750761) <= 1e-12, `got ${probability}`);
  assert.deepEqual(topPhrases, ["dies", "the end"]); // "end" has a negative contribution
  assert.equal(scorer.predictProba("\nHe dies at the end. He dies."), probability);
  assert.deepEqual(scorer.score("\nHe dies at the end. He dies.", 1).topPhrases, ["dies"]);
  assert.equal(scorer.modelVersion, "tiny-1");
  assert.equal(scorer.threshold, 0.5);
  assert.equal(scorer.nFeatures, 3);
});

test("equal contributions are ordered by term ascending", () => {
  const scorer = createScorer(
    tinyModel({ n_features: 3, vocabulary: ["bb", "aa", "cc"], idf: [1, 1, 1], coef: [0.5, 0.5, 0.5] }),
  );
  assert.deepEqual(scorer.score("cc bb aa").topPhrases, ["aa", "bb", "cc"]);
});

// The same properties must hold for the real model; use its own intercept
// rather than any hardcoded value.
const realModel = readJson(MODEL_PATH);
const cases = [
  ["tiny", tinyModel()],
  ["real", realModel],
];

for (const [name, model] of cases) {
  const scorer = createScorer(model);
  const vocab = new Set(model.vocabulary);

  test(`${name} model: empty text scores sigmoid(intercept)`, () => {
    for (const text of ["", "\n", "a I x", "!!! ... ???"]) {
      const { probability, topPhrases } = scorer.score(text);
      assert.ok(Math.abs(probability - sigmoid(model.intercept)) <= 1e-15, `text ${JSON.stringify(text)}`);
      assert.deepEqual(topPhrases, []);
    }
  });

  test(`${name} model: unknown words only score sigmoid(intercept)`, () => {
    const text = "\nzqxjv wqpzk xzqvj zqxjv";
    for (const gram of analyze(text)) assert.ok(!vocab.has(gram), `${gram} is unexpectedly in the vocabulary`);
    assert.ok(Math.abs(scorer.predictProba(text) - sigmoid(model.intercept)) <= 1e-15);
  });

  test(`${name} model: deterministic`, () => {
    const text = "Twist\nHe dies at the end and the killer is revealed to be her brother.";
    const a = scorer.score(text);
    const b = scorer.score(text);
    const c = createScorer(model).score(text);
    assert.deepEqual(a, b);
    assert.deepEqual(a, c);
    assert.ok(a.probability > 0 && a.probability < 1);
  });
}

test("extreme logits do not overflow", () => {
  assert.equal(createScorer(tinyModel({ intercept: -1000 })).predictProba(""), 0);
  assert.equal(createScorer(tinyModel({ intercept: 1000 })).predictProba(""), 1);
});

test("rejects a wrong format", () => {
  assert.throws(() => createScorer(tinyModel({ format: "veil-linear-v2" })), /format/);
  assert.throws(() => createScorer(tinyModel({ format: undefined })), /format/);
  assert.throws(() => createScorer(null), Error);
});

test("rejects a wrong tokenizer", () => {
  assert.throws(() => createScorer(tinyModel({ tokenizer: "veil-tok-v0" })), /tokenizer/);
});

test("rejects mismatched array lengths", () => {
  assert.throws(() => createScorer(tinyModel({ idf: [1, 2] })), /equal length/);
  assert.throws(() => createScorer(tinyModel({ coef: [1, 2, 3, 4] })), /equal length/);
  assert.throws(() => createScorer(tinyModel({ vocabulary: ["a"] })), /equal length/);
  assert.throws(() => createScorer(tinyModel({ n_features: 4 })), /n_features/);
  assert.throws(() => createScorer(tinyModel({ coef: "1,2,3" })), /arrays/);
});

test("rejects non-numeric weights", () => {
  assert.throws(() => createScorer(tinyModel({ intercept: "0.1" })), /intercept/);
  assert.throws(() => createScorer(tinyModel({ idf: [1, null, 2] })), /idf/);
});
