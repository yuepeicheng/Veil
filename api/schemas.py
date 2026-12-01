"""Request and response models for the Veil API (docs/api.md).

Request models forbid unknown fields and use strict types, so a client cannot
smuggle extra data (URLs, user ids) into the feedback store, and `"yes"` or `1`
is not silently accepted as a boolean.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_TEXT_CHARS = 20_000
MAX_BATCH = 64
MAX_ID_CHARS = 128
MAX_SOURCE_CHARS = 32
MAX_MODEL_VERSION_CHARS = 64

# Pydantic counts Unicode code points. JavaScript's String.length counts UTF-16
# units, which is never smaller, so a client that caps by .length stays in bounds.
ReviewText = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]


class _StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReviewIn(_StrictRequest):
    id: str | None = Field(default=None, max_length=MAX_ID_CHARS)
    text: ReviewText


class PredictBatchRequest(_StrictRequest):
    reviews: list[ReviewIn] = Field(min_length=1, max_length=MAX_BATCH)


class FeedbackRequest(_StrictRequest):
    text: ReviewText
    predicted_probability: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    user_label: bool
    model_version: str = Field(min_length=1, max_length=MAX_MODEL_VERSION_CHARS)
    source: str | None = Field(default=None, max_length=MAX_SOURCE_CHARS)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class VersionResponse(BaseModel):
    model_version: str
    format: str
    tokenizer: str
    n_features: int
    threshold: float


class PredictResult(BaseModel):
    id: str | None
    spoiler_probability: float
    is_spoiler: bool
    top_phrases: list[str]


class PredictBatchResponse(BaseModel):
    model_version: str
    threshold: float
    results: list[PredictResult]


class FeedbackResponse(BaseModel):
    status: Literal["stored"] = "stored"
    id: int
