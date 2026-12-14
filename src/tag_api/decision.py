"""The decision rule shared by the API and the training: from tag scores to predicted tags.

Kept light (NumPy and SciPy only) so that `tag-train` can tune and evaluate the very rule the API serves without
importing PyTorch.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

MAX_PREDICTED_TAGS = 5  # same cap as `top_tags` in the notebook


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


def predicted_tags_matrix(scores: np.ndarray, threshold: float, k: int = MAX_PREDICTED_TAGS) -> np.ndarray:
    """`select_tags` for every row at once, as a 0/1 matrix with one column per kept tag."""
    rows = np.arange(len(scores))[:, None]
    top_k = np.argsort(-scores, axis=1)[:, :k]
    predicted = np.zeros(scores.shape, dtype=np.int8)
    predicted[rows, top_k] = np.take_along_axis(scores, top_k, axis=1) >= threshold
    predicted[rows[:, 0], top_k[:, 0]] = 1
    return predicted


def tag_scores(pipeline, titles: list[str]) -> np.ndarray:
    """Tag scores of a scikit-learn pipeline, one row per title: `predict_proba`, or the sigmoid of the decision
    function for classifiers that have no `predict_proba` (LinearSVC)."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(titles)
    return expit(pipeline.decision_function(titles))
