// Shape of selectors.json, and string/regex checks that the fixtures (copies of
// the real IMDb markup structure) contain what the verified selectors target.
// There is no DOM in node, so these checks are structural, not a real match.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { extensionPath, readJson } from "./helpers.js";

const selectors = readJson(extensionPath("selectors.json"));
const titleFixture = readFileSync(extensionPath("tests/fixtures/imdb_featured.html"), "utf8");
const reviewsFixture = readFileSync(extensionPath("tests/fixtures/imdb_reviews_featured.html"), "utf8");

const CARD_OPEN = /<div class="[^"]*\bipc-list-card\b[^"]*">/g;

function nonEmptyString(value) {
  return typeof value === "string" && value.trim() !== "";
}

/** Split a fixture into card chunks: from one card opening to the next. */
function cardChunks(html) {
  const starts = [...html.matchAll(CARD_OPEN)].map((m) => m.index);
  return starts.map((start, i) => html.slice(start, starts[i + 1] ?? html.length));
}

/** The markup between an element with data-testid=id and the end of the document. */
function after(html, testid) {
  const i = html.indexOf(`data-testid="${testid}"`);
  assert.ok(i >= 0, `fixture has no data-testid="${testid}"`);
  return html.slice(i);
}

test("selectors.json has the expected shape", () => {
  assert.equal(selectors.version, 1);
  assert.ok(Array.isArray(selectors.containers) && selectors.containers.length > 0);
  for (const c of selectors.containers) {
    assert.deepEqual(Object.keys(c).sort(), ["body", "card", "name", "title", "verified"], c.name);
    for (const field of ["name", "card", "title", "body"]) assert.ok(nonEmptyString(c[field]), `${c.name}.${field}`);
    assert.ok(c.verified === null || /^\d{4}-\d{2}-\d{2}$/.test(c.verified), `${c.name}.verified`);
  }
  const names = selectors.containers.map((c) => c.name);
  assert.equal(new Set(names).size, names.length, "container names are unique");
  assert.deepEqual(names, ["title-page-featured", "reviews-page-featured", "reviews-page-full-list"]);
  const fb = selectors.fallback;
  assert.ok(fb && typeof fb === "object", "fallback present");
  for (const field of ["name", "card", "title", "body"]) assert.ok(nonEmptyString(fb[field]), `fallback.${field}`);
});

test("selectors avoid build-hash class names", () => {
  // sc-xxxxxxxx-N classes change on every IMDb deploy (docs/imdb_dom.md).
  for (const c of [...selectors.containers, selectors.fallback]) {
    for (const field of ["card", "title", "body"]) {
      assert.doesNotMatch(c[field], /\bsc-[0-9a-f]{6,}/, `${c.name}.${field}`);
    }
  }
});

test("selector strings have balanced brackets and quotes", () => {
  for (const c of [...selectors.containers, selectors.fallback]) {
    for (const field of ["card", "title", "body"]) {
      const s = c[field];
      assert.equal((s.match(/\[/g) || []).length, (s.match(/\]/g) || []).length, `${c.name}.${field} []`);
      assert.equal((s.match(/"/g) || []).length % 2, 0, `${c.name}.${field} quotes`);
      assert.doesNotMatch(s, /[{}]/, `${c.name}.${field} must not contain braces`);
    }
  }
});

test("verified selectors use the expected attributes and classes", () => {
  const byName = Object.fromEntries(selectors.containers.map((c) => [c.name, c]));
  assert.equal(byName["title-page-featured"].card, 'section[data-testid="UserReviews"] .ipc-list-card');
  assert.equal(byName["reviews-page-featured"].card, '[data-testid="featured-reviews-shoveler"] .ipc-list-card');
  for (const c of selectors.containers) {
    assert.equal(c.title, ".ipc-title__text");
    assert.equal(c.body, ".ipc-html-content-inner-div");
  }
});

for (const [name, html, testid, opener] of [
  ["title page", titleFixture, "UserReviews", /<section data-testid="UserReviews"/],
  ["reviews page", reviewsFixture, "featured-reviews-shoveler", /<div [^>]*data-testid="featured-reviews-shoveler"/],
]) {
  test(`${name} fixture has cards with a title and body inside the review container`, () => {
    assert.match(html, opener);
    const inside = after(html, testid);
    const chunks = cardChunks(inside);
    assert.ok(chunks.length >= (name === "title page" ? 6 : 2), `${name}: ${chunks.length} cards`);
    for (const [i, chunk] of chunks.entries()) {
      assert.match(chunk, /\bipc-list-card--click\b/, `card ${i} is clickable like on IMDb`);
      assert.match(chunk, /<h4 class="ipc-title__text">[^<]+/, `card ${i} has a title`);
      assert.match(chunk, /<div class="ipc-html-content-inner-div"[^>]*>[^<]+/, `card ${i} has a body`);
      assert.match(chunk, /data-testid|class="ipc-title-link-wrapper"/, `card ${i} keeps IMDb structure`);
    }
    // The cards sit inside the shoveler items container, as on IMDb.
    assert.ok(inside.indexOf('data-testid="shoveler-items-container"') < inside.search(CARD_OPEN));
  });

  test(`${name} fixture is self-contained`, () => {
    assert.doesNotMatch(html, /\s(?:src|href)="(?:https?:)?\/\//i, "no external src/href");
    assert.doesNotMatch(html, /@import|url\(\s*["']?(?:https?:)?\/\//i, "no external CSS");
  });
}

test("title fixture has spoilery and non-spoilery cards, a non-review body, and the add-review button", () => {
  assert.match(titleFixture, /he was dead the whole time/);
  assert.match(titleFixture, /Great acting and a beautiful score, I would watch it again\./);
  assert.match(titleFixture, /<button type="button" id="add-review">/);
  // .ipc-html-content-inner-div outside the review section must not count as a review.
  const reviewsStart = titleFixture.indexOf('data-testid="UserReviews"');
  const firstBody = titleFixture.indexOf("ipc-html-content-inner-div");
  assert.ok(firstBody >= 0 && firstBody < reviewsStart, "fixture includes a body-like element outside reviews");
});

test("the fixture matches the real capture's card structure when it is available", { skip: !hasCapture() }, () => {
  const capture = readFileSync("/tmp/veil/title_userreviews_section.html", "utf8");
  const realCard = capture.match(CARD_OPEN)[0];
  const fixtureCard = titleFixture.match(CARD_OPEN)[0];
  assert.equal(fixtureCard, realCard, "card class list copied verbatim");
  for (const testid of ["UserReviews", "user-reviews-summary-shoveler", "shoveler-items-container"]) {
    assert.ok(capture.includes(`data-testid="${testid}"`) && titleFixture.includes(`data-testid="${testid}"`));
  }
});

function hasCapture() {
  try {
    readFileSync("/tmp/veil/title_userreviews_section.html");
    return true;
  } catch {
    return false;
  }
}
