# Veil API image for a Hugging Face Docker Space.
# Build context: the directory assembled by scripts/build_space.sh (dist/hf_space/),
# which has the same layout as the repo root.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face runs Docker Spaces as uid 1000.
RUN useradd --create-home --uid 1000 user

WORKDIR /app

COPY requirements-api.txt ./
RUN pip install -r requirements-api.txt

# The veil package (scoring + tokeniser are stdlib-only); no extra deps pulled in.
COPY pyproject.toml ./
COPY src/veil/ src/veil/
RUN pip install --no-deps . && rm -rf build src/*.egg-info

COPY api/ api/
COPY models/champion/model.json models/champion/model.json

# SQLite needs a writable directory (for the db and its journal), owned by uid 1000.
RUN mkdir -p /app/data && chown -R user:user /app/data

USER user

ENV VEIL_MODEL_PATH=/app/models/champion/model.json \
    VEIL_DB_PATH=/app/data/feedback.db

EXPOSE 7860

# --no-access-log: uvicorn's access log includes query strings; the app's own
# access log records method, path, status and duration only (docs/api.md).
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
