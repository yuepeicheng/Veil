// Entry point for `node --test tests/` (and `node --test extension/tests/`).
//
// Since Node 21, positional arguments to `node --test` are file globs, not
// directories to search. A directory argument is loaded like a module, which
// resolves to this index.js. It imports every *.test.js file next to it, so
// all tests register in this run. `node --test` with no arguments still finds
// the *.test.js files directly and never loads this file.
import { readdirSync } from "node:fs";

const here = new URL("./", import.meta.url);
const files = readdirSync(here)
  .filter((name) => name.endsWith(".test.js"))
  .sort();

for (const name of files) {
  await import(new URL(name, here).href);
}
