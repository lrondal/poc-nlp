"""FastAPI app serving the predicted tags of every model found in the models directory.

Run with: uv run uvicorn tag_api.main:app
"""

from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from tag_api.registry import DEFAULT_LOADERS, LoadedModel, ModelLoader, load_models
from tag_api.settings import Settings, load_settings

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ModelChoice = Annotated[
    str | None,
    Query(description="Name of the model that predicts the tags (see GET /models). Omitted: the default model."),
]


class TitleIn(BaseModel):
    title: Title = Field(examples=["How do I parse JSON in Python?"])


class TitlesIn(BaseModel):
    titles: list[Title] = Field(min_length=1, examples=[["How do I parse JSON in Python?"]])


class TagOut(BaseModel):
    tag: str
    score: float


class TitleTags(BaseModel):
    title: str
    tags: list[TagOut]


class PredictionOut(TitleTags):
    model: str  # the model that produced the predicted tags


class BatchOut(BaseModel):
    model: str  # the model that produced the predicted tags
    predictions: list[TitleTags]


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
    models: list[str]  # best first
    default_model: str
    max_batch_size: int


class ModelOut(BaseModel):
    name: str
    description: str
    threshold: float
    kept_tags: int
    test_results: dict[str, float] | None
    is_default: bool


class ModelsOut(BaseModel):
    default: str
    models: list[ModelOut]


def create_app(settings: Settings | None = None, loaders: list[ModelLoader] | None = None) -> FastAPI:
    settings = settings or load_settings()
    loaders = DEFAULT_LOADERS if loaders is None else loaders

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.models = load_models(settings.models_dir, loaders)  # best first; fails fast if none loads
        yield

    app = FastAPI(
        title="Stack Overflow tag prediction API",
        description="Suggests Stack Overflow tags from a post title, with the model of your choice (ML model or DL model).",
        lifespan=lifespan,
    )

    def loaded_models(request: Request) -> list[LoadedModel]:
        return request.app.state.models

    def choose_model(request: Request, name: str | None) -> LoadedModel:
        ranked = loaded_models(request)
        if name is None:
            return ranked[0]
        model = next((m for m in ranked if m.name == name), None)
        if model is None:
            available = ", ".join(m.name for m in ranked)
            raise HTTPException(status_code=422, detail=f"Unknown model '{name}'. Available models: {available}.")
        return model

    def predict(model: LoadedModel, titles: list[str]) -> BatchOut:
        if len(titles) > settings.max_batch_size:
            raise HTTPException(
                status_code=422,
                detail=f"Too many titles: {len(titles)} (max {settings.max_batch_size} per request).",
            )
        predictions = model.predictor.predict(titles)
        return BatchOut(
            model=model.name,
            predictions=[
                TitleTags(title=title, tags=[TagOut(tag=t.tag, score=t.score) for t in tags])
                for title, tags in zip(titles, predictions, strict=True)
            ],
        )

    @app.get("/health")
    def health(request: Request) -> HealthOut:
        ranked = loaded_models(request)
        return HealthOut(
            status="ok",
            models=[m.name for m in ranked],
            default_model=ranked[0].name,
            max_batch_size=settings.max_batch_size,
        )

    @app.get("/models")
    def models(request: Request) -> ModelsOut:
        """The models you can choose, best first. The first one answers when no model is given."""
        ranked = loaded_models(request)
        return ModelsOut(
            default=ranked[0].name,
            models=[
                ModelOut(
                    name=m.name,
                    description=m.config.get("model", m.name),
                    threshold=m.predictor.threshold,
                    kept_tags=len(m.predictor.kept_tags),
                    test_results=m.config.get("test_results"),
                    is_default=i == 0,
                )
                for i, m in enumerate(ranked)
            ],
        )

    @app.post("/predict")
    def predict_single(request: Request, body: TitleIn, model: ModelChoice = None) -> PredictionOut:
        """Predicted tags for one title."""
        batch = predict(choose_model(request, model), [body.title])
        return PredictionOut(model=batch.model, **batch.predictions[0].model_dump())

    @app.post("/predict/batch")
    def predict_batch(request: Request, body: TitlesIn, model: ModelChoice = None) -> BatchOut:
        """Predicted tags for several titles, in the same order."""
        return predict(choose_model(request, model), body.titles)

    @app.post("/predict/batch/file")
    def predict_batch_file(request: Request, file: UploadFile, model: ModelChoice = None) -> BatchOut:
        """Predicted tags for the titles of a UTF-8 CSV file with a `title` column, in row order."""
        chosen = choose_model(request, model)  # an unknown model is reported before any CSV error
        return predict(chosen, read_titles_csv(file))

    return app


app = create_app()
