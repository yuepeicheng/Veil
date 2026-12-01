// Veil on-device scorer: the JavaScript twin of src/veil/preprocess.py and
// src/veil/scoring.py.
//
// Contracts: docs/tokenizer.md (veil-tok-v1) and docs/model_format.md
// (veil-linear-v1). If you change anything here, change the Python twin and
// regenerate tests/golden/ in the same commit.
//
// This module is pure: no chrome.* APIs, no DOM, no network. The background
// service worker imports it, and node imports it for tests and benchmarks.

export const TOKENIZER_VERSION = "veil-tok-v1";
export const MODEL_FORMAT = "veil-linear-v1";

const MIN_TOKEN_LEN = 2;
const CODE_UPPER_A = 0x41;
const CODE_UPPER_Z = 0x5a;
const CODE_APOSTROPHE = 0x27; // '
const CODE_RIGHT_QUOTE = 0x2019; // ’

/** Step 1: join title and body. A missing title becomes "". */
export function compose(title, body) {
  return (title ?? "") + "\n" + (body ?? "");
}

/**
 * Steps 2 and 3: map A-Z to a-z (nothing else), then delete ' and ’.
 * toLowerCase() is not used because it also folds non-ASCII letters.
 */
export function normalise(text) {
  let out = "";
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code === CODE_APOSTROPHE || code === CODE_RIGHT_QUOTE) continue;
    if (code >= CODE_UPPER_A && code <= CODE_UPPER_Z) {
      out += String.fromCharCode(code + 32);
    } else {
      out += text[i];
    }
  }
  return out;
}

/** Step 4: maximal runs of [a-z0-9] with length >= 2. */
export function tokenize(text) {
  const runs = normalise(text).match(/[a-z0-9]+/g) ?? [];
  return runs.filter((t) => t.length >= MIN_TOKEN_LEN);
}

/** Step 5: all unigrams in order, then all bigrams joined by one space. */
export function ngrams(tokens) {
  const grams = tokens.slice();
  for (let i = 0; i + 1 < tokens.length; i++) {
    grams.push(tokens[i] + " " + tokens[i + 1]);
  }
  return grams;
}

/** Text to the full list of n-gram features (with repeats). */
export function analyze(text) {
  return ngrams(tokenize(text));
}

/** Two branches so neither Math.exp() can overflow. */
function sigmoid(z) {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

function finiteNumber(value, field) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`model field ${field} must be a finite number`);
  }
  return value;
}

/**
 * Build a scorer from a parsed veil-linear-v1 model object.
 * Throws Error on a wrong format, wrong tokenizer, or mismatched arrays.
 */
export function createScorer(model) {
  if (model === null || typeof model !== "object") {
    throw new Error("model must be an object");
  }
  if (model.format !== MODEL_FORMAT) {
    throw new Error(`unsupported model format ${JSON.stringify(model.format)}; expected ${MODEL_FORMAT}`);
  }
  if (model.tokenizer !== TOKENIZER_VERSION) {
    throw new Error(`model tokenizer ${JSON.stringify(model.tokenizer)} != ${TOKENIZER_VERSION}`);
  }
  const { vocabulary, idf, coef } = model;
  if (!Array.isArray(vocabulary) || !Array.isArray(idf) || !Array.isArray(coef)) {
    throw new Error("vocabulary, idf and coef must be arrays");
  }
  if (vocabulary.length !== idf.length || vocabulary.length !== coef.length) {
    throw new Error(
      `vocabulary, idf and coef must have equal length (got ${vocabulary.length}, ${idf.length}, ${coef.length})`,
    );
  }
  if (model.n_features !== undefined && model.n_features !== vocabulary.length) {
    throw new Error(`n_features ${model.n_features} != vocabulary length ${vocabulary.length}`);
  }
  const intercept = finiteNumber(model.intercept, "intercept");
  const threshold = finiteNumber(model.threshold, "threshold");
  const nFeatures = vocabulary.length;

  // term -> feature index. Like the Python dict comprehension, a repeated term
  // keeps its last index.
  const index = new Map();
  const idfArr = new Float64Array(nFeatures);
  const coefArr = new Float64Array(nFeatures);
  for (let j = 0; j < nFeatures; j++) {
    if (typeof vocabulary[j] !== "string") throw new Error(`vocabulary[${j}] must be a string`);
    index.set(vocabulary[j], j);
    idfArr[j] = finiteNumber(idf[j], `idf[${j}]`);
    coefArr[j] = finiteNumber(coef[j], `coef[${j}]`);
  }

  /** Returns {logit, indices (ascending), contribs (parallel to indices)}. */
  function contributions(text) {
    // counts keyed by feature index; n-grams outside the vocabulary are ignored.
    const counts = new Map();
    for (const gram of analyze(text)) {
      const j = index.get(gram);
      if (j !== undefined) counts.set(j, (counts.get(j) ?? 0) + 1);
    }
    if (counts.size === 0) return { logit: intercept, indices: [], contribs: [] };

    // Ascending feature index fixes the summation order (Python does the same).
    const indices = Array.from(counts.keys()).sort((a, b) => a - b);
    const weights = new Float64Array(indices.length);
    let sumSq = 0;
    for (let i = 0; i < indices.length; i++) {
      const j = indices[i];
      const w = (1 + Math.log(counts.get(j))) * idfArr[j]; // sublinear tf * idf
      weights[i] = w;
      sumSq += w * w;
    }
    const norm = Math.sqrt(sumSq);
    const contribs = new Float64Array(indices.length);
    let logit = intercept;
    for (let i = 0; i < indices.length; i++) {
      const c = coefArr[indices[i]] * (weights[i] / norm);
      contribs[i] = c;
      logit += c;
    }
    return { logit, indices, contribs };
  }

  function predictProba(text) {
    return sigmoid(contributions(text).logit);
  }

  /** Probability plus up to k n-grams that pushed the score up the most. */
  function score(text, k = 3) {
    const { logit, indices, contribs } = contributions(text);
    const positive = [];
    for (let i = 0; i < indices.length; i++) {
      if (contribs[i] > 0) positive.push({ c: contribs[i], term: vocabulary[indices[i]] });
    }
    // Contribution descending, ties by term ascending (plain < on strings).
    positive.sort((a, b) => {
      if (a.c !== b.c) return b.c - a.c;
      if (a.term < b.term) return -1;
      if (a.term > b.term) return 1;
      return 0;
    });
    return {
      probability: sigmoid(logit),
      topPhrases: positive.slice(0, k).map((p) => p.term),
    };
  }

  return {
    score,
    predictProba,
    modelVersion: String(model.model_version),
    threshold,
    nFeatures,
  };
}
