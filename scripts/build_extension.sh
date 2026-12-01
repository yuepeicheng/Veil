#!/usr/bin/env bash
# Build dist/veil-extension.zip from extension/, ready for "Load unpacked" or
# the Chrome Web Store. Run from anywhere:
#
#   bash scripts/build_extension.sh
#
# Fails if the shipped model is not byte-identical to the champion
# (docs/model_format.md: the two copies must match).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/extension"
DIST="$ROOT/dist"
ZIP="$DIST/veil-extension.zip"
SHIPPED="$EXT/model/model.json"
CHAMPION="$ROOT/models/champion/model.json"

fail() {
  echo "build_extension: $*" >&2
  exit 1
}

command -v zip >/dev/null 2>&1 || fail "the 'zip' command is required"
[[ -f "$CHAMPION" ]] || fail "missing $CHAMPION (train a model first: python -m veil.train)"
[[ -f "$SHIPPED" ]] || fail "missing $SHIPPED (copy the champion into the extension)"
if ! cmp -s "$SHIPPED" "$CHAMPION"; then
  fail "extension/model/model.json differs from models/champion/model.json.
  Copy the champion into the extension (cp models/champion/model.json extension/model/model.json),
  then regenerate the golden files (python -m veil.export --golden) and rerun the tests."
fi

for file in manifest.json background.js content.js content.css scorer.js selectors.json \
  popup.html popup.js popup.css icons/icon16.png icons/icon48.png icons/icon128.png; do
  [[ -f "$EXT/$file" ]] || fail "missing extension/$file"
done

mkdir -p "$DIST"
rm -f "$ZIP"
(
  cd "$EXT"
  # -X: no extra file attributes, -q: quiet. Test, bench and dev-only files stay out.
  zip -r -X -q "$ZIP" . \
    -x 'tests/*' 'bench/*' 'icons/make_icons.py' 'package.json' 'package-lock.json' \
       'node_modules/*' '*.DS_Store' '*/__pycache__/*'
)

version="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$SHIPPED")"
echo "built $ZIP ($(wc -c <"$ZIP" | tr -d ' ') bytes, model $version)"
unzip -l "$ZIP"
