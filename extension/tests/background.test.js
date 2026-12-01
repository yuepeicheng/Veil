// Runs background.js in node against a fake `chrome` and `fetch`, to check the
// message contract and that the network is only used for opted-in feedback.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { beforeEach, test } from "node:test";

import { createScorer } from "../scorer.js";
import { extensionPath, MODEL_PATH, readJson } from "./helpers.js";

const EXTENSION_ID = "abcdefghijklmnopabcdefghijklmnop";
const BASE = `chrome-extension://${EXTENSION_ID}/`;

function storageArea() {
  let data = {};
  return {
    async get(keys) {
      const list = typeof keys === "string" ? [keys] : keys;
      return Object.fromEntries(list.filter((k) => k in data).map((k) => [k, structuredClone(data[k])]));
    },
    async set(items) {
      data = { ...data, ...structuredClone(items) };
    },
    reset(items = {}) {
      data = structuredClone(items);
    },
    dump() {
      return data;
    },
  };
}

const sync = storageArea();
const local = storageArea();
let listener = null;
const posts = [];
let postBehaviour = "ok"; // "ok" | "http-500" | "network-error"

globalThis.chrome = {
  runtime: {
    id: EXTENSION_ID,
    getURL: (path) => BASE + path,
    onMessage: { addListener: (fn) => (listener = fn) },
  },
  storage: { sync, local },
};

globalThis.fetch = async (url, init = {}) => {
  if (url.startsWith(BASE)) {
    const path = url.slice(BASE.length);
    const file = path === "model/model.json" ? MODEL_PATH : extensionPath(path);
    const body = readFileSync(file, "utf8");
    return { ok: true, status: 200, json: async () => JSON.parse(body) };
  }
  posts.push({ url, init });
  if (postBehaviour === "network-error") throw new TypeError("Failed to fetch");
  if (postBehaviour === "http-500") return { ok: false, status: 500 };
  return { ok: true, status: 201 };
};

const { normaliseApiUrl } = await import("../background.js");

function send(message, sender = { id: EXTENSION_ID }) {
  return new Promise((resolve) => {
    const keepOpen = listener(message, sender, resolve);
    if (keepOpen !== true) resolve(undefined);
  });
}

const model = readJson(MODEL_PATH);
const reference = createScorer(model);
const selectors = readJson(extensionPath("selectors.json"));

beforeEach(() => {
  sync.reset();
  local.reset();
  posts.length = 0;
  postBehaviour = "ok";
});

test("getConfig returns selectors and the model threshold by default", async () => {
  const config = await send({ type: "veil:getConfig" });
  assert.deepEqual(config.selectors, selectors);
  assert.equal(config.threshold, model.threshold);
  assert.equal(config.modelThreshold, model.threshold);
  assert.equal(config.enabled, true);
  assert.equal(config.modelVersion, model.model_version);
});

test("getConfig honours sync threshold and enabled", async () => {
  sync.reset({ threshold: 0.31, enabled: false });
  const config = await send({ type: "veil:getConfig" });
  assert.equal(config.threshold, 0.31);
  assert.equal(config.modelThreshold, model.threshold);
  assert.equal(config.enabled, false);
});

test("score returns one result per item, matching the scorer", async () => {
  const items = [
    { key: "a", text: "Twist\nHe was dead the whole time and she dies at the end." },
    { key: "b", text: "Great\nGreat acting and a beautiful score, I would watch it again." },
  ];
  const response = await send({ type: "veil:score", items });
  assert.equal(response.results.length, 2);
  for (const [i, result] of response.results.entries()) {
    const expected = reference.score(items[i].text);
    assert.equal(result.key, items[i].key);
    assert.equal(result.probability, expected.probability);
    assert.deepEqual(result.topPhrases, expected.topPhrases);
  }
  assert.ok(typeof response.ms === "number" && response.ms >= 0);
  assert.equal(posts.length, 0, "scoring must not touch the network");
});

test("feedback is stored locally unless the user opted in", async () => {
  const response = await send({
    type: "veil:feedback",
    text: "t\nb",
    predictedProbability: 0.2,
    userLabel: true,
    modelVersion: "m",
  });
  assert.deepEqual(response, { status: "stored_locally" });
  assert.equal(posts.length, 0);
  const queue = local.dump().feedbackQueue;
  assert.equal(queue.length, 1);
  assert.equal(queue[0].text, "t\nb");
  assert.equal(queue[0].user_label, true);
});

test("opted-in feedback is POSTed to apiUrl/feedback", async () => {
  sync.reset({ sendFeedback: true, apiUrl: "https://veil.example.org/api/" });
  const response = await send({
    type: "veil:feedback",
    text: "t\nb",
    predictedProbability: 0.8,
    userLabel: false,
    modelVersion: "m1",
  });
  assert.deepEqual(response, { status: "sent" });
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, "https://veil.example.org/api/feedback");
  assert.equal(posts[0].init.method, "POST");
  assert.deepEqual(JSON.parse(posts[0].init.body), {
    text: "t\nb",
    predicted_probability: 0.8,
    user_label: false,
    model_version: "m1",
    source: "imdb",
  });
  assert.equal(local.dump().feedbackQueue, undefined);
});

test("feedback falls back to the local queue on HTTP and network errors, or a non-https URL", async () => {
  const message = { type: "veil:feedback", text: "x", predictedProbability: 0.5, userLabel: true, modelVersion: "m" };
  for (const [behaviour, apiUrl, expectPost] of [
    ["http-500", "https://veil.example.org", true],
    ["network-error", "https://veil.example.org", true],
    ["ok", "http://veil.example.org", false],
    ["ok", "", false],
  ]) {
    sync.reset({ sendFeedback: true, apiUrl });
    local.reset();
    posts.length = 0;
    postBehaviour = behaviour;
    assert.deepEqual(await send(message), { status: "stored_locally" }, `${behaviour} ${apiUrl}`);
    assert.equal(posts.length, expectPost ? 1 : 0);
    assert.equal(local.dump().feedbackQueue.length, 1);
  }
});

test("the local feedback queue keeps the newest 200", async () => {
  const old = Array.from({ length: 200 }, (_, i) => ({ text: `old ${i}` }));
  local.reset({ feedbackQueue: old });
  await send({ type: "veil:feedback", text: "newest", predictedProbability: 0.1, userLabel: true, modelVersion: "m" });
  const queue = local.dump().feedbackQueue;
  assert.equal(queue.length, 200);
  assert.equal(queue[0].text, "old 1");
  assert.equal(queue.at(-1).text, "newest");
});

test("stats are stored as lastStats", async () => {
  await send({ type: "veil:stats", scored: 6, blurred: 2, ms: 1.5 });
  const { lastStats } = local.dump();
  assert.equal(lastStats.scored, 6);
  assert.equal(lastStats.blurred, 2);
  assert.equal(lastStats.ms, 1.5);
});

test("messages from other extensions and unknown types are ignored", async () => {
  assert.equal(await send({ type: "veil:getConfig" }, { id: "someone-else" }), undefined);
  assert.equal(await send({ type: "veil:nope" }), undefined);
});

test("normaliseApiUrl accepts only https", () => {
  assert.equal(normaliseApiUrl("https://a.example/"), "https://a.example");
  assert.equal(normaliseApiUrl(" https://a.example/v1// "), "https://a.example/v1");
  assert.equal(normaliseApiUrl("http://a.example"), null);
  assert.equal(normaliseApiUrl("javascript:alert(1)"), null);
  assert.equal(normaliseApiUrl("https://user:pw@a.example"), null);
  assert.equal(normaliseApiUrl("not a url"), null);
  assert.equal(normaliseApiUrl(undefined), null);
});
