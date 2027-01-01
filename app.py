import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator
from starlette.responses import RedirectResponse

from hate.constants import APP_HOST, APP_PORT
from hate.pipeline.prediction_pipeline import HATE_LABEL, NO_HATE_LABEL, PredictionPipeline
from hate.pipeline.train_pipeline import TrainPipeline

MAX_TEXT_LENGTH = 5000
MAX_BATCH_SIZE = 100

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.getenv("VKR_OFFLINE_MODEL") == "1":
        _cached_offline_pipeline()
    yield


app = FastAPI(title="Hate Speech Classification API", lifespan=_lifespan)


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, items: list[str]) -> list[str]:
        for idx, item in enumerate(items):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"texts[{idx}] must be a non-empty string")
            if len(item) > MAX_TEXT_LENGTH:
                raise ValueError(f"texts[{idx}] exceeds max length {MAX_TEXT_LENGTH}")
        return items


class PredictionItem(BaseModel):
    text: str
    label: str
    score: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictionItem]


@lru_cache(maxsize=1)
def _cached_offline_pipeline() -> PredictionPipeline:
    from hate.ml.baseline import build_offline_baseline

    return build_offline_baseline().pipeline


def get_prediction_pipeline() -> PredictionPipeline:
    if os.getenv("VKR_OFFLINE_MODEL") == "1":
        return _cached_offline_pipeline()
    return PredictionPipeline()


@app.get("/", tags=["authentication"])
async def index():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["system"])
async def health():
    mode = "offline" if os.getenv("VKR_OFFLINE_MODEL") == "1" else "gcs"
    return {"status": "ok", "mode": mode}


@app.get("/train", tags=["training"])
async def training():
    try:
        train_pipeline = TrainPipeline()
        train_pipeline.run_pipeline()
        return Response("Training successful !!")
    except Exception as e:
        return Response(f"Error Occurred! {e}", status_code=500)


@app.post("/predict", tags=["inference"])
async def predict_route(
    text: Annotated[str, Query(min_length=1, max_length=MAX_TEXT_LENGTH)],
    pipeline: Annotated[PredictionPipeline, Depends(get_prediction_pipeline)],
):
    if not text.strip():
        raise HTTPException(status_code=422, detail="text must not be blank")
    try:
        return pipeline.run_pipeline(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
async def predict_batch_route(
    payload: BatchPredictRequest,
    pipeline: Annotated[PredictionPipeline, Depends(get_prediction_pipeline)],
):
    try:
        items = []
        for raw_text in payload.texts:
            score = pipeline.predict_proba(raw_text)
            label = HATE_LABEL if score > pipeline.threshold else NO_HATE_LABEL
            items.append(PredictionItem(text=raw_text, label=label, score=round(score, 6)))
        return BatchPredictResponse(predictions=items)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


if __name__ == "__main__":
    uvicorn.run(app, host=APP_HOST, port=APP_PORT)
