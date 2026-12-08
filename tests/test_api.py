from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tag_api.main import create_app
from tag_api.predictor import ScoredTag
from tag_api.settings import Settings

MAX_BATCH_SIZE = 3


class FakePredictor:
    """Tags every title with `python`, plus `json` when the title mentions it."""

    kept_tags = ["json", "python"]
    threshold = 0.5

    def __init__(self, model_dir: Path):
        pass

    def predict(self, titles):
        return [
            [ScoredTag("python", 0.9)] + ([ScoredTag("json", 0.7)] if "json" in t.lower() else []) for t in titles
        ]


@pytest.fixture
def client():
    settings = Settings(model_dir=Path("unused"), max_batch_size=MAX_BATCH_SIZE)
    with TestClient(create_app(settings, predictor_factory=FakePredictor)) as client:
        yield client


def test_health_reports_model_and_limit(client):
    assert client.get("/health").json() == {"status": "ok", "kept_tags": 2, "threshold": 0.5, "max_batch_size": 3}


def test_predict_single_title(client):
    response = client.post("/predict", json={"title": "Parse JSON in Python"})
    assert response.status_code == 200
    assert response.json() == {
        "title": "Parse JSON in Python",
        "tags": [{"tag": "python", "score": 0.9}, {"tag": "json", "score": 0.7}],
    }


@pytest.mark.parametrize("body", [{"title": ""}, {"title": "   "}, {}])
def test_predict_rejects_missing_or_blank_title(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_predict_batch_keeps_title_order(client):
    response = client.post("/predict/batch", json={"titles": ["Parse JSON", "Python loops"]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [p["title"] for p in predictions] == ["Parse JSON", "Python loops"]
    assert [len(p["tags"]) for p in predictions] == [2, 1]


@pytest.mark.parametrize("titles", [[], ["ok", ""], ["ok", "  "]])
def test_predict_batch_rejects_empty_list_or_blank_title(client, titles):
    assert client.post("/predict/batch", json={"titles": titles}).status_code == 422


def test_predict_batch_rejects_more_titles_than_the_limit(client):
    response = client.post("/predict/batch", json={"titles": ["t"] * (MAX_BATCH_SIZE + 1)})
    assert response.status_code == 422
    assert "max 3" in response.json()["detail"]


def test_predict_batch_accepts_exactly_the_limit(client):
    assert client.post("/predict/batch", json={"titles": ["t"] * MAX_BATCH_SIZE}).status_code == 200
