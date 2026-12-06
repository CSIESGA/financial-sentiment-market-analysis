from typing import Literal
from pydantic import BaseModel, Field, field_validator

ModelID = Literal["a", "b", "c", "d"]
Sentiment = Literal["negative", "neutral", "positive"]

class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    model: Literal["a", "b", "c", "d", "all"] = "all"

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be blank")
        return value.strip()

class Prediction(BaseModel):
    model_id: ModelID
    model_name: str
    sentiment: Sentiment
    probabilities: dict[Sentiment, float]
    sentiment_score: float
    latency_ms: float
    load_ms: float

class PredictResponse(BaseModel):
    results: list[Prediction]
    errors: dict[str, str]
