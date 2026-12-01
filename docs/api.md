# Veil API contract (M5)

FastAPI app at `api/main.py`. The browser does not need the API to blur
reviews; scoring is on-device. The API exists for opt-in feedback, health and
version checks, and server-side scoring of the same model (useful for tests and
for heavier models later).

Model: loads `veil-linear-v1` JSON from `$VEIL_MODEL_PATH`
(default `models/champion/model.json`) with `veil.scoring.LinearModel`.
Database: SQLite at `$VEIL_DB_PATH` (default `data/feedback.db`).

## Limits

| Limit | Value | On violation |
| --- | --- | --- |
| Characters per review text | 20,000 | 422 |
| Reviews per batch | 64 | 422 |
| Empty batch | not allowed | 422 |
| Request body | JSON only | 422 on malformed JSON or wrong types |

## Privacy rule

Review text is never logged or stored, except text that arrives through
`POST /feedback`, which the user sent deliberately. Access logs record path,
status, and timing only.

## Endpoints

### `GET /health`
`200 {"status": "ok"}`

### `GET /version`
`200 {"model_version": str, "format": "veil-linear-v1", "tokenizer": "veil-tok-v1", "n_features": int, "threshold": float}`

### `POST /predict_batch`
Request:
```json
{"reviews": [{"id": "r1", "text": "Title\nBody of the review..."}]}
```
`id` is an optional client string (max 128 chars), echoed back. `text` is
already composed as `title + "\n" + body`.

Response `200`:
```json
{
  "model_version": "lr-...",
  "threshold": 0.43,
  "results": [
    {"id": "r1", "spoiler_probability": 0.87, "is_spoiler": true, "top_phrases": ["dies", "the ending", "twist"]}
  ]
}
```

### `POST /feedback`
Request:
```json
{
  "text": "Title\nBody...",
  "predicted_probability": 0.12,
  "user_label": true,
  "model_version": "lr-...",
  "source": "imdb"
}
```
`user_label` is what the user says is right (`true` = spoiler). `source` is
optional, max 32 chars. No URLs, user ids, or other personal data are accepted;
unknown fields are rejected (422).

Response `201`: `{"status": "stored", "id": 17}`

Stored row: `id, created_at (UTC), text, text_sha256, predicted_probability,
user_label, model_version, source`.

### `GET /feedback/export?since_id=0`
Owner-only export for the retraining job (`.github/workflows/retrain.yml`).
Disabled (404) unless `$VEIL_EXPORT_TOKEN` is set on the server; then requires
`Authorization: Bearer <token>` (401 otherwise, compared in constant time).

Response `200`: `{"rows": [{id, created_at, text, text_sha256, predicted_probability, user_label, model_version, source}], "count": int}`
with `id > since_id`, in id order.

## CORS

Allowed origins: `chrome-extension://*` patterns via `allow_origin_regex`
`^chrome-extension://[a-p]{32}$`. Methods `GET, POST`. No credentials.
