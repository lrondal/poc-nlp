import numpy as np
import pytest

from tag_api.predictor import ModelNotFoundError, ScoredTag, TagPredictor, select_tags
from tag_api.settings import DEFAULT_MODEL_DIR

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


def test_missing_model_folder_raises_a_helpful_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="models-v1"):
        TagPredictor(tmp_path)


@pytest.mark.skipif(not DEFAULT_MODEL_DIR.is_dir(), reason="trained DL model not downloaded")
def test_real_model_predicts_python_for_a_python_title():
    predictor = TagPredictor(DEFAULT_MODEL_DIR)
    [tags] = predictor.predict(["How do I parse JSON in Python?"])
    assert "python" in [t.tag for t in tags]
