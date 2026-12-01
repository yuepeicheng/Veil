"""Tests for the M5 API (docs/api.md). Uses the real champion model file; no dataset needed."""

import hashlib
import json
import logging
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import db
from api.main import DEFAULT_MODEL_PATH, create_app
from veil.preprocess import TOKENIZER_VERSION
from veil.scoring import MODEL_FORMAT, LinearModel

SPOILERY = "Twist\nHe dies at the end and the killer is revealed in the final scene."
PLAIN = "Great film\nThe acting was wonderful and the music was lovely."
NO_VOCAB = "zzqxv\nqqzzx vvxqz"
EXTENSION_ORIGIN = "chrome-extension://" + "abcdefghijklmnop" * 2


@pytest.fixture(scope="module")
def model() -> LinearModel:
    return LinearModel.load(DEFAULT_MODEL_PATH)


@pytest.fixture(scope="module")
def model_payload() -> dict:
    return json.loads(DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "feedback.db"


@pytest.fixture
def client(db_path: Path) -> Iterator[TestClient]:
    # The context manager runs the lifespan, which loads the model and creates the DB.
    with TestClient(create_app(model_path=DEFAULT_MODEL_PATH, db_path=db_path)) as c:
        yield c


def feedback_body(**overrides: object) -> dict:
    body = {
        "text": SPOILERY,
        "predicted_probability": 0.12,
        "user_label": True,
        "model_version": "dev-0",
        "source": "imdb",
    }
    body.update(overrides)
    return body


# --- health and version ---------------------------------------------------


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_version_matches_model_file(client: TestClient, model_payload: dict) -> None:
    r = client.get("/version")
    assert r.status_code == 200
    assert r.json() == {
        "model_version": model_payload["model_version"],
        "format": MODEL_FORMAT,
        "tokenizer": TOKENIZER_VERSION,
        "n_features": model_payload["n_features"],
        "threshold": model_payload["threshold"],
    }
    assert model_payload["format"] == MODEL_FORMAT
    assert model_payload["tokenizer"] == TOKENIZER_VERSION


def test_startup_fails_on_missing_model(tmp_path: Path) -> None:
    app = create_app(model_path=tmp_path / "missing.json", db_path=tmp_path / "f.db")
    with pytest.raises(FileNotFoundError), TestClient(app):
        pass


# --- predict_batch --------------------------------------------------------


def test_predict_single(client: TestClient, model: LinearModel) -> None:
    r = client.post("/predict_batch", json={"reviews": [{"id": "r1", "text": SPOILERY}]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == model.model_version
    assert body["threshold"] == model.threshold
    [result] = body["results"]
    expected = model.score(SPOILERY)
    assert result["id"] == "r1"
    assert abs(result["spoiler_probability"] - expected.probability) <= 1e-12
    assert result["is_spoiler"] == (expected.probability >= model.threshold)
    assert result["top_phrases"] == expected.top_phrases
    assert len(result["top_phrases"]) <= 3


def test_predict_multi_preserves_order_and_ids(client: TestClient, model: LinearModel) -> None:
    reviews = [
        {"id": "a", "text": SPOILERY},
        {"text": PLAIN},
        {"id": "c", "text": NO_VOCAB},
    ]
    r = client.post("/predict_batch", json={"reviews": reviews})
    assert r.status_code == 200
    results = r.json()["results"]
    assert [res["id"] for res in results] == ["a", None, "c"]
    for review, res in zip(reviews, results, strict=True):
        expected = model.score(review["text"])
        assert abs(res["spoiler_probability"] - expected.probability) <= 1e-12
        assert res["is_spoiler"] == (expected.probability >= model.threshold)
        assert res["top_phrases"] == expected.top_phrases


def test_is_spoiler_uses_threshold_inclusively(
    tmp_path: Path, model: LinearModel, model_payload: dict
) -> None:
    # Put the threshold exactly on one review's probability: >= means it is blurred.
    p = model.predict_proba(SPOILERY)
    payload = dict(model_payload, threshold=p)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    reviews = [{"text": SPOILERY}, {"text": NO_VOCAB}]
    with TestClient(create_app(model_path=path, db_path=tmp_path / "f.db")) as c:
        body = c.post("/predict_batch", json={"reviews": reviews}).json()
    assert body["threshold"] == p
    flags = [res["is_spoiler"] for res in body["results"]]
    expected_no_vocab = model.predict_proba(NO_VOCAB) >= p
    assert flags == [True, expected_no_vocab]


def test_empty_batch_422(client: TestClient) -> None:
    assert client.post("/predict_batch", json={"reviews": []}).status_code == 422


def test_batch_of_64_ok_and_65_rejected(client: TestClient) -> None:
    ok = client.post("/predict_batch", json={"reviews": [{"text": PLAIN}] * 64})
    assert ok.status_code == 200
    assert len(ok.json()["results"]) == 64
    assert client.post("/predict_batch", json={"reviews": [{"text": PLAIN}] * 65}).status_code == 422


def test_text_length_limits(client: TestClient) -> None:
    max_text = ("spoiler " * 2500)[:20_000]
    assert len(max_text) == 20_000
    assert client.post("/predict_batch", json={"reviews": [{"text": max_text}]}).status_code == 200
    too_long = max_text + "x"
    assert client.post("/predict_batch", json={"reviews": [{"text": too_long}]}).status_code == 422


def test_empty_text_422(client: TestClient) -> None:
    assert client.post("/predict_batch", json={"reviews": [{"text": ""}]}).status_code == 422


def test_id_length_limit(client: TestClient) -> None:
    ok = client.post("/predict_batch", json={"reviews": [{"id": "i" * 128, "text": PLAIN}]})
    assert ok.status_code == 200
    bad = client.post("/predict_batch", json={"reviews": [{"id": "i" * 129, "text": PLAIN}]})
    assert bad.status_code == 422


def test_missing_text_422(client: TestClient) -> None:
    r = client.post("/predict_batch", json={"reviews": [{"id": "r1"}]})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "reviews", 0, "text"]


@pytest.mark.parametrize(
    "body",
    [
        {"reviews": [{"text": 123}]},
        {"reviews": [{"text": None}]},
        {"reviews": [{"id": 5, "text": PLAIN}]},
        {"reviews": {"text": PLAIN}},
        {"reviews": "nope"},
        [{"text": PLAIN}],
    ],
)
def test_wrong_types_422(client: TestClient, body: object) -> None:
    assert client.post("/predict_batch", json=body).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"reviews": [{"text": PLAIN, "url": "https://www.imdb.com/title/tt0000001/"}]},
        {"reviews": [{"text": PLAIN}], "user": "alice"},
    ],
)
def test_extra_field_422(client: TestClient, body: dict) -> None:
    assert client.post("/predict_batch", json=body).status_code == 422


def test_malformed_json_422(client: TestClient) -> None:
    r = client.post(
        "/predict_batch", content=b'{"reviews": [{"text": "abc"', headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "json_invalid"


def test_non_json_content_type_422(client: TestClient) -> None:
    r = client.post(
        "/predict_batch",
        content=json.dumps({"reviews": [{"text": PLAIN}]}),
        headers={"content-type": "text/plain"},
    )
    assert r.status_code == 422


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/predict_batch", {"reviews": [{"text": "MARKER-too-long " + "x" * 20_000}]}),
        ("/predict_batch", {"reviews": [{"text": ["MARKER-in-a-list"]}]}),
        ("/predict_batch", {"reviews": [{"text": "MARKER-extra", "url": "MARKER-url"}]}),
        ("/feedback", feedback_body(text="MARKER-feedback", predicted_probability=1.5)),
        ("/feedback", feedback_body(text="MARKER-feedback", url="MARKER-url")),
    ],
)
def test_422_body_does_not_echo_input(client: TestClient, path: str, body: dict) -> None:
    r = client.post(path, json=body)
    assert r.status_code == 422
    assert "MARKER" not in r.text
    for err in r.json()["detail"]:
        assert set(err) == {"loc", "msg", "type"}


# --- feedback -------------------------------------------------------------


def test_feedback_stored(client: TestClient, db_path: Path) -> None:
    before = datetime.now(UTC)
    r = client.post("/feedback", json=feedback_body())
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "stored"
    assert isinstance(body["id"], int)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM feedback WHERE id = ?", (body["id"],)).fetchone()
    assert row is not None
    assert set(row.keys()) == {
        "id", "created_at", "text", "text_sha256", "predicted_probability",
        "user_label", "model_version", "source",
    }
    assert row["text"] == SPOILERY
    assert row["text_sha256"] == hashlib.sha256(SPOILERY.encode("utf-8")).hexdigest()
    assert row["predicted_probability"] == 0.12
    assert row["user_label"] == 1
    assert row["model_version"] == "dev-0"
    assert row["source"] == "imdb"
    created = datetime.strptime(row["created_at"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)
    assert before - timedelta(seconds=1) <= created <= datetime.now(UTC) + timedelta(seconds=1)


def test_feedback_source_optional_and_ids_increase(client: TestClient, db_path: Path) -> None:
    body = feedback_body(user_label=False)
    del body["source"]
    first = client.post("/feedback", json=body)
    second = client.post("/feedback", json=feedback_body())
    assert first.status_code == second.status_code == 201
    assert second.json()["id"] > first.json()["id"]
    rows = db.export_feedback(db_path)
    assert rows[0]["source"] is None
    assert rows[0]["user_label"] is False
    assert rows[1]["user_label"] is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"url": "https://www.imdb.com/title/tt0000001/"},
        {"user_id": "u1"},
        {"predicted_probability": 1.5},
        {"predicted_probability": -0.01},
        {"predicted_probability": "0.5"},
        {"user_label": "yes"},
        {"user_label": 1},
        {"text": ""},
        {"text": "x" * 20_001},
        {"model_version": "m" * 65},
        {"model_version": ""},
        {"source": "s" * 33},
    ],
)
def test_feedback_invalid_422(client: TestClient, db_path: Path, overrides: dict) -> None:
    assert client.post("/feedback", json=feedback_body(**overrides)).status_code == 422
    assert db.count_feedback(db_path) == 0


@pytest.mark.parametrize("field", ["text", "predicted_probability", "user_label", "model_version"])
def test_feedback_missing_required_field_422(client: TestClient, field: str) -> None:
    body = feedback_body()
    del body[field]
    assert client.post("/feedback", json=body).status_code == 422


def test_feedback_probability_bounds_inclusive(client: TestClient) -> None:
    for p in (0, 0.0, 1, 1.0):
        assert client.post("/feedback", json=feedback_body(predicted_probability=p)).status_code == 201


# --- db helpers for the retraining job ------------------------------------


def test_count_and_export_feedback(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "feedback.db"
    db.init_db(path)
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    for i in range(3):
        db.insert_feedback(
            path,
            text=f"review {i}",
            predicted_probability=0.1 * i,
            user_label=i % 2 == 0,
            model_version="dev-0",
            source=None,
            created_at=t0 + timedelta(days=i),
        )
    assert db.count_feedback(path) == 3
    assert db.count_feedback(path, since=t0 + timedelta(days=1)) == 2
    assert db.count_feedback(path, since=t0 + timedelta(days=10)) == 0
    rows = db.export_feedback(path)
    assert [r["text"] for r in rows] == ["review 0", "review 1", "review 2"]
    assert rows[1]["created_at"] == "2026-01-02T00:00:00.000000Z"
    assert rows[1]["text_sha256"] == hashlib.sha256(b"review 1").hexdigest()


def test_count_feedback_rejects_naive_datetime(tmp_path: Path) -> None:
    path = tmp_path / "feedback.db"
    db.init_db(path)
    with pytest.raises(ValueError):
        db.count_feedback(path, since=datetime(2026, 1, 1))


# --- CORS -----------------------------------------------------------------


def _preflight(client: TestClient, origin: str) -> object:
    return client.options(
        "/predict_batch",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )


def test_cors_preflight_extension_allowed(client: TestClient) -> None:
    r = _preflight(client, EXTENSION_ORIGIN)
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == EXTENSION_ORIGIN
    assert "POST" in r.headers["access-control-allow-methods"]
    assert "access-control-allow-credentials" not in r.headers


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "chrome-extension://" + "q" * 32,  # outside a-p
        "chrome-extension://" + "a" * 31,
        "chrome-extension://" + "a" * 32 + ".evil.example",
    ],
)
def test_cors_preflight_other_origins_rejected(client: TestClient, origin: str) -> None:
    r = _preflight(client, origin)
    assert r.status_code == 400
    assert "access-control-allow-origin" not in r.headers


def test_cors_simple_request_headers(client: TestClient) -> None:
    ok = client.get("/health", headers={"Origin": EXTENSION_ORIGIN})
    assert ok.headers["access-control-allow-origin"] == EXTENSION_ORIGIN
    evil = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers


# --- privacy --------------------------------------------------------------


def _all_log_text(caplog: pytest.LogCaptureFixture) -> str:
    parts: list[str] = []
    for record in caplog.records:
        parts.append(record.getMessage())
        parts.append(repr(record.args))
        parts.append(repr(record.__dict__))
    return "\n".join(parts)


def test_predict_batch_never_logs_review_text(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "Secretmarker\nthe butler zqxwvmarker did it"
    caplog.set_level(logging.DEBUG)
    ok = client.post("/predict_batch", json={"reviews": [{"id": "r1", "text": secret}]})
    bad = client.post("/predict_batch", json={"reviews": [{"text": secret + "x" * 20_000}]})
    assert (ok.status_code, bad.status_code) == (200, 422)

    access = [r.getMessage() for r in caplog.records if r.name == "veil.api"]
    assert any(m.startswith("POST /predict_batch 200 ") for m in access)
    assert any(m.startswith("POST /predict_batch 422 ") for m in access)
    logged = _all_log_text(caplog)
    assert "zqxwvmarker" not in logged
    assert "Secretmarker" not in logged


def test_feedback_does_not_log_review_text(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    r = client.post("/feedback", json=feedback_body(text="Feedbackmarker\nprivate words"))
    assert r.status_code == 201
    assert "Feedbackmarker" not in _all_log_text(caplog)


# --- owner-only feedback export (M11) -----------------------------------------


def test_export_disabled_without_token(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VEIL_EXPORT_TOKEN", raising=False)
    assert client.get("/feedback/export").status_code == 404


def test_export_requires_exact_bearer_token(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEIL_EXPORT_TOKEN", "s3cret-token")
    assert client.post("/feedback", json=feedback_body()).status_code == 201
    assert client.post("/feedback", json=feedback_body(text=PLAIN, user_label=False)).status_code == 201
    assert client.get("/feedback/export").status_code == 401
    assert client.get("/feedback/export", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = client.get("/feedback/export", headers={"Authorization": "Bearer s3cret-token"})
    assert ok.status_code == 200
    rows = ok.json()["rows"]
    assert [r["text"] for r in rows] == [SPOILERY, PLAIN]
    assert [r["user_label"] for r in rows] == [True, False]
    later = client.get("/feedback/export?since_id=1", headers={"Authorization": "Bearer s3cret-token"})
    assert [r["text"] for r in later.json()["rows"]] == [PLAIN]
