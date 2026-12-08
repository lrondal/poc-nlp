"""FastAPI app serving the DL model's predicted tags.

Run with: uv run uvicorn tag_api.main:app
"""

from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Protocol

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from tag_api.predictor import ScoredTag, TagPredictor
from tag_api.settings import Settings, load_settings

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Predictor(Protocol):
    kept_tags: list[str]
    threshold: float

    def predict(self, titles: list[str]) -> list[list[ScoredTag]]: ...


class TitleIn(BaseModel):
    title: Title = Field(examples=["How do I parse JSON in Python?"])


class TitlesIn(BaseModel):
    titles: list[Title] = Field(min_length=1, examples=[["How do I parse JSON in Python?"]])


class TagOut(BaseModel):
    tag: str
    score: float


class PredictionOut(BaseModel):
    title: str
    tags: list[TagOut]


class BatchOut(BaseModel):
    predictions: list[PredictionOut]


def read_titles_csv(file: UploadFile) -> list[str]:
    """Titles from a UTF-8 CSV with a `title` column, in row order. Other columns are ignored."""
    try:
        df = pd.read_csv(file.file, dtype=str, keep_default_na=False, skip_blank_lines=False, encoding="utf-8")
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise HTTPException(status_code=422, detail=f"Unreadable CSV file (expected UTF-8): {e}") from e
    if "title" not in df.columns:
        raise HTTPException(status_code=422, detail="The CSV file has no 'title' column.")
    titles = [t.strip() for t in df["title"]]
    if not titles:
        raise HTTPException(status_code=422, detail="The CSV file has no rows.")
    blank_lines = [i + 2 for i, t in enumerate(titles) if not t]  # +2: header line, 1-based numbering
    if blank_lines:
        raise HTTPException(status_code=422, detail=f"Empty title on CSV line(s): {blank_lines}.")
    return titles


class HealthOut(BaseModel):
    status: str
    kept_tags: int
    threshold: float
    max_batch_size: int


def create_app(
    settings: Settings | None = None,
    predictor_factory: Callable[[Path], Predictor] = TagPredictor,
) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor_factory(settings.model_dir)  # fails fast if the model is missing
        yield

    app = FastAPI(
        title="Stack Overflow tag prediction API",
        description="Suggests Stack Overflow tags from a post title, using the fine-tuned DistilBERT (DL model).",
        lifespan=lifespan,
    )

    def predict(request: Request, titles: list[str]) -> list[PredictionOut]:
        if len(titles) > settings.max_batch_size:
            raise HTTPException(
                status_code=422,
                detail=f"Too many titles: {len(titles)} (max {settings.max_batch_size} per request).",
            )
        predictions = request.app.state.predictor.predict(titles)
        return [
            PredictionOut(title=title, tags=[TagOut(tag=t.tag, score=t.score) for t in tags])
            for title, tags in zip(titles, predictions, strict=True)
        ]

    @app.get("/health")
    def health(request: Request) -> HealthOut:
        predictor = request.app.state.predictor
        return HealthOut(
            status="ok",
            kept_tags=len(predictor.kept_tags),
            threshold=predictor.threshold,
            max_batch_size=settings.max_batch_size,
        )

    @app.post("/predict")
    def predict_single(request: Request, body: TitleIn) -> PredictionOut:
        """Predicted tags for one title."""
        return predict(request, [body.title])[0]

    @app.post("/predict/batch")
    def predict_batch(request: Request, body: TitlesIn) -> BatchOut:
        """Predicted tags for several titles, in the same order."""
        return BatchOut(predictions=predict(request, body.titles))

    @app.post("/predict/batch/file")
    def predict_batch_file(request: Request, file: UploadFile) -> BatchOut:
        """Predicted tags for the titles of a UTF-8 CSV file with a `title` column, in row order."""
        return BatchOut(predictions=predict(request, read_titles_csv(file)))

    return app


app = create_app()
