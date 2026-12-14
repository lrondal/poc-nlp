import numpy as np
import pytest

from tag_api.decision import ScoredTag, apply_rule, predicted_tags_matrix, select_tags
from tag_api.registry import DL_MODEL_LOADER, ML_MODEL_LOADER
from tag_api.settings import DEFAULT_MODELS_DIR

TAGS = ["a", "b", "c", "d", "e", "f", "g"]


def test_select_tags_keeps_tags_above_threshold_best_first():
    scores = np.array([0.1, 0.8, 0.5, 0.2, 0.0, 0.0, 0.0])
    assert select_tags(scores, TAGS, threshold=0.4) == [ScoredTag("b", 0.8), ScoredTag("c", 0.5)]


def test_select_tags_returns_best_tag_when_none_reaches_threshold():
    scores = np.array([0.1, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0])
    assert select_tags(scores, TAGS, threshold=0.4) == [ScoredTag("b", 0.3)]


def test_select_tags_caps_at_five_tags():
    scores = np.full(len(TAGS), 0.9)
    assert len(select_tags(scores, TAGS, threshold=0.4)) == 5


def test_apply_rule_uses_each_title_threshold_or_the_default():
    rows = np.array([[0.1, 0.8, 0.5, 0.2, 0.0, 0.0, 0.0]] * 3)
    tagged = apply_rule(rows, TAGS, default=0.4, thresholds=[None, 0.6, 0.15])
    assert [[t.tag for t in tags] for tags in tagged] == [["b", "c"], ["b"], ["b", "c", "d"]]


def test_apply_rule_without_thresholds_uses_the_default():
    rows = np.array([[0.1, 0.8, 0.5, 0.2, 0.0, 0.0, 0.0]])
    assert [t.tag for t in apply_rule(rows, TAGS, default=0.4, thresholds=None)[0]] == ["b", "c"]


@pytest.mark.parametrize(
    "loader, folder",
    [
        (ML_MODEL_LOADER, DEFAULT_MODELS_DIR / "tfidf_logreg_tag_predictor"),
        (DL_MODEL_LOADER, DEFAULT_MODELS_DIR / "distilbert_tag_predictor"),
    ],
    ids=["ml_model", "dl_model"],
)
def test_real_model_predicts_python_for_a_python_title(loader, folder):
    if not folder.is_dir():
        pytest.skip(f"trained model not downloaded: {folder}")
    assert loader.can_load(folder)
    [tags] = loader.load(folder).predict(["How do I parse JSON in Python?"])
    assert "python" in [t.tag for t in tags]


def test_predicted_tags_matrix_marks_the_same_tags_as_the_api_rule_capped_at_five():
    rows = np.array(
        [
            [0.1, 0.8, 0.5, 0.2, 0.0, 0.0, 0.0],  # two tags reach the threshold
            [0.1, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0],  # none does: the best one
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4],  # all do: the best five
        ]
    )
    matrix = predicted_tags_matrix(rows, threshold=0.4)
    assert [[TAGS[i] for i in np.flatnonzero(row)] for row in matrix] == [["b", "c"], ["b"], ["a", "b", "c", "d", "e"]]
