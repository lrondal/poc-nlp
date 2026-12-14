"""Load the models saved by the notebook and turn titles into predicted tags.

No training data is needed: the kept tags, the decision threshold (and the DL model's max length)
all come from the model folder's `tagging_config.json`. Both models apply the same decision rule; the
threshold of the config is the default one, and each title can be given its own.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_PREDICTED_TAGS = 5  # same cap as `top_tags` in the notebook
INFERENCE_BATCH_SIZE = 32  # same as training in the notebook
MODELS_RELEASE_URL = "https://github.com/lrondal/poc-nlp/releases/tag/v1.0.0"


@dataclass(frozen=True)
class ScoredTag:
    tag: str
    score: float


def select_tags(
    scores: np.ndarray, kept_tags: list[str], threshold: float, k: int = MAX_PREDICTED_TAGS
) -> list[ScoredTag]:
    """Decision rule of the notebook: the top-k tags whose tag score reaches the threshold, at least the best one."""
    order = np.argsort(-scores)[:k]
    chosen = [i for i in order if scores[i] >= threshold] or [order[0]]
    return [ScoredTag(kept_tags[i], round(float(scores[i]), 3)) for i in chosen]


def apply_rule(
    rows: np.ndarray, kept_tags: list[str], default: float, thresholds: list[float | None] | None
) -> list[list[ScoredTag]]:
    """The decision rule per title, with the title's own threshold when given, the model's one otherwise."""
    thresholds = thresholds or [None] * len(rows)
    return [
        select_tags(row, kept_tags, default if threshold is None else threshold)
        for row, threshold in zip(rows, thresholds, strict=True)
    ]


def read_tagging_config(model_dir: Path) -> dict:
    return json.loads((model_dir / "tagging_config.json").read_text())


class SklearnTagPredictor:
    """The ML model: a scikit-learn pipeline (TF-IDF + one-vs-rest classifiers) saved as `model.joblib`."""

    def __init__(self, model_dir: Path):
        config = read_tagging_config(model_dir)
        self.kept_tags: list[str] = config["kept_tags"]
        self.threshold: float = config["threshold"]
        self.pipeline = joblib.load(model_dir / "model.joblib")

    @staticmethod
    def tag_scores(pipeline, titles: list[str]) -> np.ndarray:
        """Tag scores in [0, 1], one row per title: the classifiers' probabilities, or the sigmoid of their decision
        function for those without probabilities (LinearSVC)."""
        if hasattr(pipeline, "predict_proba"):
            return pipeline.predict_proba(titles)
        return expit(pipeline.decision_function(titles))

    def predict(self, titles: list[str], thresholds: list[float | None] | None = None) -> list[list[ScoredTag]]:
        """Predicted tags for each title, in the same order. A missing threshold means the model's own."""
        return apply_rule(self.tag_scores(self.pipeline, titles), self.kept_tags, self.threshold, thresholds)


class TagPredictor:
    """The DL model: a fine-tuned Hugging Face DistilBERT (`config.json` plus weights)."""

    def __init__(self, model_dir: Path):
        config = read_tagging_config(model_dir)
        self.kept_tags: list[str] = config["kept_tags"]
        self.threshold: float = config["threshold"]
        self.max_len: int = config["max_len"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    @torch.no_grad()
    def scores(self, titles: list[str]) -> np.ndarray:
        """Tag scores in [0, 1], one row per title, one column per kept tag."""
        out = []
        for start in range(0, len(titles), INFERENCE_BATCH_SIZE):
            enc = self.tokenizer(
                titles[start : start + INFERENCE_BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out)

    def predict(self, titles: list[str], thresholds: list[float | None] | None = None) -> list[list[ScoredTag]]:
        """Predicted tags for each title, in the same order. A missing threshold means the model's own."""
        return apply_rule(self.scores(titles), self.kept_tags, self.threshold, thresholds)
