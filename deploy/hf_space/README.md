---
title: Veil API
emoji: 🎬
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Veil API

Server side of [Veil](https://github.com/yuepeicheng/Veil), a browser extension that blurs
spoilers in IMDb reviews. The extension scores reviews on-device; this API
offers the same model for server-side scoring, plus health/version checks and
an opt-in feedback endpoint.

Endpoints (contract: `docs/api.md` in the Veil repo):

- `GET /health`
- `GET /version`: model version, format, tokenizer, feature count, threshold
- `POST /predict_batch`: up to 64 reviews, 20,000 characters each
- `POST /feedback`: stores a review the user chose to report, with their label

Privacy: review text is never logged. Only text sent to `/feedback` is stored.

## Storage is ephemeral

Feedback goes to SQLite at `/app/data/feedback.db`. The disk of a Space is
not persistent by default, so **all stored feedback is lost whenever the Space
restarts, rebuilds or goes to sleep**. To keep it, attach persistent storage
(for example a storage bucket mounted read-write at `/data`) and set the Space
variable `VEIL_DB_PATH=/data/feedback.db`.

## Configuration

| Variable | Default |
| --- | --- |
| `VEIL_MODEL_PATH` | `/app/models/champion/model.json` |
| `VEIL_DB_PATH` | `/app/data/feedback.db` |
| `VEIL_EXPORT_TOKEN` (Space **secret**) | unset, which disables `GET /feedback/export`. Set it to a long random string and store the same value as the GitHub secret `VEIL_EXPORT_TOKEN` for the weekly retrain job. |
