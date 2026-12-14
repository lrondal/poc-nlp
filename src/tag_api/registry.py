"""Discover the models in the models directory and pick the default one.

Every subfolder of the models directory is a candidate model, named after its folder. The first
loader whose check accepts the folder builds its predictor. Adding a model family means adding a loader.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from tag_api.decision import ScoredTag
from tag_api.predictor import MODELS_RELEASE_URL, SklearnTagPredictor, TagPredictor, read_tagging_config

logger = logging.getLogger(__name__)

METADATA_FIELDS = ("data_version", "trained_at", "algo")  # optional in tagging_config.json


class Predictor(Protocol):
    kept_tags: list[str]
    threshold: float  # the default decision threshold, from tagging_config.json

    def predict(self, titles: list[str], thresholds: list[float | None] | None = None) -> list[list[ScoredTag]]: ...


@dataclass(frozen=True)
class ModelLoader:
    can_load: Callable[[Path], bool]  # decides from the files present in the folder
    load: Callable[[Path], Predictor]


@dataclass(frozen=True)
class LoadedModel:
    name: str
    predictor: Predictor
    config: dict[str, Any]  # the folder's tagging_config.json

    @property
    def micro_f1(self) -> float | None:
        return (self.config.get("test_results") or {}).get("micro_f1")

    @property
    def metadata(self) -> dict[str, str | None]:
        """Data version, training date and algorithm; None when missing or not a string (older model folders)."""
        return {key: value if isinstance(value := self.config.get(key), str) else None for key in METADATA_FIELDS}


class NoModelLoadedError(RuntimeError):
    pass


def _load_folder(folder: Path, loaders: list[ModelLoader]) -> LoadedModel:
    if not (folder / "tagging_config.json").is_file():
        raise ValueError("no tagging_config.json")
    loader = next((loader for loader in loaders if loader.can_load(folder)), None)
    if loader is None:
        raise ValueError("no loader recognises its files")
    return LoadedModel(name=folder.name, predictor=loader.load(folder), config=read_tagging_config(folder))


def rank(models: list[LoadedModel]) -> list[LoadedModel]:
    """Best first: highest test micro-F1, models without it last, ties broken by name."""
    return sorted(models, key=lambda m: (m.micro_f1 is None, -(m.micro_f1 or 0.0), m.name))


def load_models(models_dir: Path, loaders: list[ModelLoader]) -> list[LoadedModel]:
    """Every loadable model folder of `models_dir`, best first. Fails if none can be loaded."""
    folders = sorted(p for p in models_dir.iterdir() if p.is_dir()) if models_dir.is_dir() else []
    models, skipped = [], []
    for folder in folders:
        try:
            models.append(_load_folder(folder, loaders))
        except Exception as e:  # one bad folder must not take the whole API down
            logger.warning("Skipping model folder '%s': %s", folder, e)
            skipped.append(f"{folder.name} ({e})")
    if not models:
        reasons = "; ".join(skipped) or "no model folder"
        raise NoModelLoadedError(
            f"No model could be loaded from '{models_dir}': {reasons}. Download the models listed in "
            f"deployed_models.txt with `python scripts/download_models.py` (each one is a release of "
            f"{MODELS_RELEASE_URL}), or point MODELS_DIR to a folder of model folders."
        )
    return rank(models)


ML_MODEL_LOADER = ModelLoader(can_load=lambda folder: (folder / "model.joblib").is_file(), load=SklearnTagPredictor)
DL_MODEL_LOADER = ModelLoader(
    can_load=lambda folder: (folder / "config.json").is_file()
    and any((folder / w).is_file() for w in ("model.safetensors", "pytorch_model.bin")),
    load=TagPredictor,
)
DEFAULT_LOADERS = [ML_MODEL_LOADER, DL_MODEL_LOADER]
