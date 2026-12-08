"""Runtime settings, read from environment variables so they can change without touching the code."""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_DIR = Path("models/distilbert_tag_predictor")
DEFAULT_MAX_BATCH_SIZE = 50


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    max_batch_size: int


def load_settings() -> Settings:
    max_batch_size = int(os.environ.get("MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE))
    if max_batch_size < 1:
        raise ValueError(f"MAX_BATCH_SIZE must be at least 1, got {max_batch_size}")
    return Settings(
        model_dir=Path(os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR)),
        max_batch_size=max_batch_size,
    )
