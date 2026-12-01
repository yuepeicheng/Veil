#!/usr/bin/env bash
# Assemble a ready-to-push Hugging Face Docker Space at dist/hf_space/.
# Pushes nothing and logs in nowhere; it prints the commands to run yourself.
#
# Usage: bash scripts/build_space.sh [hf-username/space-name]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/dist/hf_space"
SPACE_ID="${1:-<hf-username>/veil-api}"
MODEL="$ROOT/models/champion/model.json"

for path in deploy/hf_space/Dockerfile deploy/hf_space/README.md requirements-api.txt \
            pyproject.toml api/main.py src/veil/scoring.py models/champion/model.json; do
  [[ -e "$ROOT/$path" ]] || { echo "missing $path" >&2; exit 1; }
done

# Refuse to run without a model that the API can load (format/tokenizer check).
python3 - "$MODEL" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
assert m.get("format") == "veil-linear-v1", f"bad format {m.get('format')!r}"
assert m.get("tokenizer") == "veil-tok-v1", f"bad tokenizer {m.get('tokenizer')!r}"
print(f"model {m['model_version']}: {m['n_features']} features, threshold {m['threshold']}")
PY

rm -rf "$OUT"
mkdir -p "$OUT/src" "$OUT/models/champion"
cp "$ROOT/deploy/hf_space/Dockerfile" "$ROOT/deploy/hf_space/README.md" "$OUT/"
cp "$ROOT/requirements-api.txt" "$ROOT/pyproject.toml" "$OUT/"
cp -R "$ROOT/api" "$OUT/api"
cp -R "$ROOT/src/veil" "$OUT/src/veil"
cp "$MODEL" "$OUT/models/champion/model.json"
find "$OUT" -name "__pycache__" -type d -prune -exec rm -rf {} +
find "$OUT" \( -name "*.pyc" -o -name ".DS_Store" \) -delete

echo
echo "Assembled $OUT:"
(cd "$OUT" && find . -type f | sort | sed 's|^\./|  |')

model_bytes=$(wc -c < "$MODEL" | tr -d ' ')
# Space URL host: <user>-<name>.hf.space, lowercased, "/", "_" and "." become "-".
SPACE_HOST="$(echo "$SPACE_ID" | tr '/_.' '---' | tr '[:upper:]' '[:lower:]').hf.space"
cat <<EOF

Next steps (run these yourself; they need your Hugging Face account).

0. Docker Spaces on the free cpu-basic hardware may need a PRO subscription;
   without one, creating the Space can fail with HTTP 402.

1. Log in and create the Space (or create it at https://huggingface.co/new-space, SDK: Docker, blank):
     pip install -U huggingface_hub
     hf auth login
     hf repos create ${SPACE_ID} --repo-type space --sdk docker

2a. Upload with the hf CLI:
     hf upload ${SPACE_ID} "${OUT}" . --repo-type space --commit-message "Deploy Veil API"

2b. Or push with git:
     git clone https://huggingface.co/spaces/${SPACE_ID} /tmp/veil-space
     cp -R "${OUT}/." /tmp/veil-space/
     cd /tmp/veil-space && git add -A && git commit -m "Deploy Veil API" && git push

3. Check it once the build finishes:
     curl https://${SPACE_HOST}/health
     curl -X POST https://${SPACE_HOST}/predict_batch -H 'Content-Type: application/json' \\
          -d '{"reviews": [{"id": "r1", "text": "Twist\\nHe dies at the end."}]}'
EOF

if (( model_bytes > 10 * 1024 * 1024 )); then
  cat <<EOF

NOTE: model.json is ${model_bytes} bytes (> 10 MB). With the git route, track it
with Git LFS/Xet before committing:
     cd /tmp/veil-space && git lfs install && git lfs track "models/champion/model.json" && git add .gitattributes
(The hf upload route handles large files automatically.)
EOF
fi
