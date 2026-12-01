// Shared paths for the extension tests. Everything is resolved relative to this
// file, so `node --test tests/` (from extension/) and
// `node --test extension/tests/` (from the repo root) behave the same.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export const TESTS_DIR = fileURLToPath(new URL("./", import.meta.url));
export const EXTENSION_DIR = fileURLToPath(new URL("../", import.meta.url));
export const REPO_DIR = fileURLToPath(new URL("../../", import.meta.url));

export const GOLDEN_TOKENIZER = fileURLToPath(new URL("../../tests/golden/tokenizer_cases.json", import.meta.url));
export const GOLDEN_REVIEWS = fileURLToPath(new URL("../../tests/golden/reviews.json", import.meta.url));
export const SHIPPED_MODEL = fileURLToPath(new URL("../model/model.json", import.meta.url));
export const CHAMPION_MODEL = fileURLToPath(new URL("../../models/champion/model.json", import.meta.url));

/** Model under test: extension/model/model.json unless VEIL_MODEL_PATH is set. */
export const MODEL_PATH = process.env.VEIL_MODEL_PATH || SHIPPED_MODEL;

export function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

export function extensionPath(relative) {
  return fileURLToPath(new URL(`../${relative}`, import.meta.url));
}
