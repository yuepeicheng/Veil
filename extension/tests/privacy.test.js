// Static privacy checks: review text may only leave the browser through the
// opt-in feedback POST in background.js. Everything else is network-free.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { extensionPath } from "./helpers.js";

const NETWORK = /\b(fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|importScripts)\b|\bnew\s+Image\b/;

function source(file) {
  // Drop // and /* */ comments so prose cannot trigger or hide a match.
  return readFileSync(extensionPath(file), "utf8")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "");
}

for (const file of ["content.js", "popup.js", "scorer.js"]) {
  test(`${file} has no network APIs`, () => {
    assert.doesNotMatch(source(file), NETWORK);
  });
}

test("content.js is a classic script wrapped in an IIFE", () => {
  const src = source("content.js").trim();
  assert.doesNotMatch(src, /^\s*(import|export)\s/m);
  assert.match(src, /^\(\(\) => \{/);
  assert.match(src, /\}\)\(\);$/);
});

test("content.js composes text exactly like scorer.js", () => {
  const content = source("content.js");
  const scorer = source("scorer.js");
  const body = /return \(title \?\? ""\) \+ "\\n" \+ \(body \?\? ""\);/;
  assert.match(content, body);
  assert.match(scorer, body);
});

test("content.js only logs counts and timings, never review text", () => {
  const logs = source("content.js").match(/console\.(log|info|debug)\([^;]*;/g) || [];
  for (const line of logs) assert.doesNotMatch(line, /\btext\b|\btitle\b|\bbody\b/, line);
});

test("background.js fetches only packaged files and the feedback endpoint", () => {
  const calls = source("background.js").match(/\bfetch\([^)]*\)?/g) || [];
  assert.ok(calls.length >= 2, "expected the packaged-file fetch and the feedback fetch");
  for (const call of calls) {
    assert.ok(
      call.startsWith("fetch(chrome.runtime.getURL(") || call.startsWith("fetch(`${apiUrl}/feedback`"),
      `unexpected fetch: ${call}`,
    );
  }
});
