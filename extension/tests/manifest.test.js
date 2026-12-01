import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";

import { extensionPath, readJson } from "./helpers.js";

const raw = readFileSync(extensionPath("manifest.json"), "utf8");
const manifest = JSON.parse(raw);

test("Manifest V3 with name and version", () => {
  assert.equal(manifest.manifest_version, 3);
  assert.equal(manifest.name, "Veil");
  assert.equal(manifest.version, "0.1.0");
  assert.ok(typeof manifest.description === "string" && manifest.description.length > 0);
});

test("permissions are exactly storage, with no host access", () => {
  assert.deepEqual(manifest.permissions, ["storage"]);
  assert.equal(manifest.host_permissions, undefined);
  assert.equal(manifest.optional_permissions, undefined);
  assert.equal(manifest.optional_host_permissions, undefined);
  assert.equal(manifest.web_accessible_resources, undefined);
  assert.ok(!raw.includes("<all_urls>"));
});

test("content script only runs on imdb.com title pages, at document_start", () => {
  assert.equal(manifest.content_scripts.length, 1);
  const cs = manifest.content_scripts[0];
  assert.deepEqual(cs.matches, ["https://www.imdb.com/title/*", "https://m.imdb.com/title/*"]);
  for (const match of cs.matches) assert.match(match, /^https:\/\/(www|m)\.imdb\.com\/title\/\*$/);
  assert.equal(cs.run_at, "document_start");
  assert.deepEqual(cs.js, ["content.js"]);
  assert.deepEqual(cs.css, ["content.css"]);
});

test("background is a module service worker", () => {
  assert.deepEqual(manifest.background, { service_worker: "background.js", type: "module" });
});

test("popup and icons exist", () => {
  assert.equal(manifest.action.default_popup, "popup.html");
  for (const size of ["16", "48", "128"]) {
    const path = manifest.icons[size];
    assert.equal(path, `icons/icon${size}.png`);
    const png = readFileSync(extensionPath(path));
    assert.deepEqual([...png.subarray(0, 8)], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], `${path} is a PNG`);
    assert.equal(png.readUInt32BE(16), Number(size), `${path} width`);
    assert.equal(png.readUInt32BE(20), Number(size), `${path} height`);
  }
});

test("every file the manifest references exists", () => {
  const cs = manifest.content_scripts[0];
  const files = [
    manifest.background.service_worker,
    manifest.action.default_popup,
    ...cs.js,
    ...cs.css,
    ...Object.values(manifest.icons),
    ...Object.values(manifest.action.default_icon),
    "scorer.js",
    "selectors.json",
    "model/model.json",
  ];
  for (const file of files) assert.ok(existsSync(extensionPath(file)), file);
});

test("package.json has no dependencies", () => {
  const pkg = readJson(extensionPath("package.json"));
  assert.equal(pkg.type, "module");
  assert.equal(pkg.dependencies, undefined);
  assert.equal(pkg.devDependencies, undefined);
});
