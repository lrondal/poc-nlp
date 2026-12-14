import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tag_api.main import create_app
from tag_api.decision import ScoredTag
from tag_api.registry import ModelLoader
from tag_api.settings import Settings

MAX_BATCH_SIZE = 3
MARKER = "fake.model"


class FakePredictor:
    """Scores `python` 0.9 for every title and `json` 0.7 when the title mentions it, keeps those reaching the
    threshold (at least `python`), then adds `from-<folder>` to show which model ran."""

    def __init__(self, folder: Path):
        config = json.loads((folder / "tagging_config.json").read_text())
        self.kept_tags = config["kept_tags"]
        self.threshold = config["threshold"]
        self.name = folder.name

    def predict(self, titles, thresholds=None):
        thresholds = thresholds or [None] * len(titles)
        return [
            [ScoredTag("python", 0.9)]
            + ([ScoredTag("json", 0.7)] if "json" in t.lower() and 0.7 >= (th or self.threshold) else [])
            + [ScoredTag(f"from-{self.name}", 0.1)]
            for t, th in zip(titles, thresholds, strict=True)
        ]


FAKE_LOADER = ModelLoader(can_load=lambda folder: (folder / MARKER).is_file(), load=FakePredictor)


def add_model(models_dir: Path, name: str, micro_f1: float | None = None, **config) -> Path:
    """A fake model folder: a tagging_config.json plus the marker file the fake loader recognises."""
    folder = models_dir / name
    folder.mkdir(parents=True)
    test_results = None if micro_f1 is None else {"micro_f1": micro_f1, "macro_f1": 0.4, "p@1": 0.6, "r@3": 0.7}
    config = {"model": f"Fake {name}", "kept_tags": ["json", "python"], "threshold": 0.5, **config}
    if test_results is not None:
        config["test_results"] = test_results
    (folder / "tagging_config.json").write_text(json.dumps(config))
    (folder / MARKER).touch()
    return folder


def make_client(models_dir: Path, loaders=(FAKE_LOADER,)) -> TestClient:
    settings = Settings(models_dir=models_dir, max_batch_size=MAX_BATCH_SIZE)
    return TestClient(create_app(settings, loaders=list(loaders)))


@pytest.fixture
def models_dir(tmp_path):
    return tmp_path / "models"


@pytest.fixture
def client(models_dir):
    add_model(models_dir, "ml_model", micro_f1=0.53, threshold=0.31)
    add_model(
        models_dir, "dl_model", micro_f1=0.55, threshold=0.14, data_version="v2", trained_at="2026-12-14T15:30:00+00:00", algo="logreg"
    )
    with make_client(models_dir) as client:
        yield client


def test_models_lists_every_loaded_model_with_its_metrics_and_metadata(client):
    assert client.get("/models").json() == {
        "default": "dl_model",
        "models": [
            {
                "name": "dl_model",
                "description": "Fake dl_model",
                "threshold": 0.14,
                "kept_tags": 2,
                "test_results": {"micro_f1": 0.55, "macro_f1": 0.4, "p@1": 0.6, "r@3": 0.7},
                "data_version": "v2",
                "trained_at": "2026-12-14T15:30:00+00:00",
                "algo": "logreg",
                "is_default": True,
            },
            {
                "name": "ml_model",
                "description": "Fake ml_model",
                "threshold": 0.31,
                "kept_tags": 2,
                "test_results": {"micro_f1": 0.53, "macro_f1": 0.4, "p@1": 0.6, "r@3": 0.7},
                "data_version": None,
                "trained_at": None,
                "algo": None,
                "is_default": False,
            },
        ],
    }


def test_health_reports_models_default_and_limit(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "models": ["dl_model", "ml_model"],
        "default_model": "dl_model",
        "max_batch_size": 3,
    }


def test_predict_single_title_uses_the_default_model(client):
    response = client.post("/predict", json={"title": "Parse JSON in Python"})
    assert response.status_code == 200
    assert response.json() == {
        "model": "dl_model",
        "title": "Parse JSON in Python",
        "threshold": 0.14,
        "tags": [{"tag": "python", "score": 0.9}, {"tag": "json", "score": 0.7}, {"tag": "from-dl_model", "score": 0.1}],
    }


def predicted_by(prediction: dict) -> list[str]:
    return [t["tag"] for t in prediction["tags"] if t["tag"].startswith("from-")]


def test_predict_single_title_with_the_chosen_model(client):
    body = client.post("/predict", params={"model": "ml_model"}, json={"title": "Python loops"}).json()
    assert body["model"] == "ml_model"
    assert predicted_by(body) == ["from-ml_model"]


def test_predict_batch_with_the_chosen_model(client):
    body = client.post("/predict/batch", params={"model": "ml_model"}, json={"titles": ["a", "b"]}).json()
    assert body["model"] == "ml_model"
    assert [predicted_by(p) for p in body["predictions"]] == [["from-ml_model"], ["from-ml_model"]]


def test_predict_batch_file_with_the_chosen_model(client):
    files = {"file": ("titles.csv", b"title\na\n", "text/csv")}
    body = client.post("/predict/batch/file", params={"model": "ml_model"}, files=files).json()
    assert body["model"] == "ml_model"
    assert predicted_by(body["predictions"][0]) == ["from-ml_model"]


def test_predict_batch_uses_the_default_model(client):
    body = client.post("/predict/batch", json={"titles": ["a"]}).json()
    assert body["model"] == "dl_model"
    assert predicted_by(body["predictions"][0]) == ["from-dl_model"]


@pytest.mark.parametrize(
    "path, kwargs",
    [
        ("/predict", {"json": {"title": "a"}}),
        ("/predict/batch", {"json": {"titles": ["a"]}}),
        ("/predict/batch/file", {"files": {"file": ("titles.csv", b"title\na\n", "text/csv")}}),
    ],
)
def test_unknown_model_is_rejected_with_the_available_names(client, path, kwargs):
    response = client.post(path, params={"model": "nope"}, **kwargs)
    assert response.status_code == 422
    assert "dl_model" in response.json()["detail"] and "ml_model" in response.json()["detail"]


@pytest.mark.parametrize("body", [{"title": ""}, {"title": "   "}, {}])
def test_predict_rejects_missing_or_blank_title(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_predict_batch_keeps_title_order(client):
    response = client.post("/predict/batch", json={"titles": ["Parse JSON", "Python loops"]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [p["title"] for p in predictions] == ["Parse JSON", "Python loops"]
    assert [len(p["tags"]) for p in predictions] == [3, 2]


@pytest.mark.parametrize("titles", [[], ["ok", ""], ["ok", "  "]])
def test_predict_batch_rejects_empty_list_or_blank_title(client, titles):
    assert client.post("/predict/batch", json={"titles": titles}).status_code == 422


def test_predict_batch_rejects_more_titles_than_the_limit(client):
    response = client.post("/predict/batch", json={"titles": ["t"] * (MAX_BATCH_SIZE + 1)})
    assert response.status_code == 422
    assert "max 3" in response.json()["detail"]


def test_predict_batch_accepts_exactly_the_limit(client):
    assert client.post("/predict/batch", json={"titles": ["t"] * MAX_BATCH_SIZE}).status_code == 200


def upload(client, content: bytes):
    return client.post("/predict/batch/file", files={"file": ("titles.csv", content, "text/csv")})


def test_predict_batch_file_keeps_row_order_and_ignores_other_columns(client):
    response = upload(client, b"id,title\n1,Parse JSON\n2,Python loops\n")
    assert response.status_code == 200
    assert [p["title"] for p in response.json()["predictions"]] == ["Parse JSON", "Python loops"]


def test_predict_batch_file_handles_quoted_titles_with_commas(client):
    response = upload(client, 'title\n"Lists, dicts and sets in Python"\n'.encode())
    assert response.json()["predictions"][0]["title"] == "Lists, dicts and sets in Python"


def test_predict_batch_file_rejects_missing_title_column(client):
    response = upload(client, b"id,text\n1,Parse JSON\n")
    assert response.status_code == 422
    assert "'title' column" in response.json()["detail"]


def test_predict_batch_file_reports_lines_with_empty_titles(client):
    response = upload(client, b"id,title\n1,Parse JSON\n2,\n3,  \n")
    assert response.status_code == 422
    assert "[3, 4]" in response.json()["detail"]


@pytest.mark.parametrize("content", [b"", b"title\n", "title\ncaf\xe9\n".encode("latin-1")])
def test_predict_batch_file_rejects_empty_or_non_utf8_file(client, content):
    assert upload(client, content).status_code == 422


def test_predict_batch_file_rejects_more_titles_than_the_limit(client):
    content = ("title\n" + "t\n" * (MAX_BATCH_SIZE + 1)).encode()
    assert upload(client, content).status_code == 422


def model_names(client) -> list[str]:
    return [m["name"] for m in client.get("/models").json()["models"]]


def test_models_without_metrics_rank_last_and_ties_are_broken_by_name(models_dir):
    add_model(models_dir, "a_no_metrics")
    add_model(models_dir, "c_tied", micro_f1=0.5)
    add_model(models_dir, "b_tied", micro_f1=0.5)
    add_model(models_dir, "d_worse", micro_f1=0.4)
    add_model(models_dir, "z_zero", micro_f1=0.0)
    with make_client(models_dir) as client:
        assert model_names(client) == ["b_tied", "c_tied", "d_worse", "z_zero", "a_no_metrics"]
        assert client.get("/models").json()["default"] == "b_tied"
        assert client.get("/models").json()["models"][-1]["test_results"] is None


def test_models_report_unreadable_metadata_as_missing(models_dir):
    add_model(models_dir, "odd_model", micro_f1=0.5, data_version=2, trained_at=None, algo=["logreg"])
    with make_client(models_dir) as client:
        [model] = client.get("/models").json()["models"]
    assert (model["data_version"], model["trained_at"], model["algo"]) == (None, None, None)


def failing_load(folder: Path):
    raise OSError("corrupt weights")


def test_invalid_folders_are_skipped_and_the_others_still_load(models_dir):
    add_model(models_dir, "good", micro_f1=0.5)
    (models_dir / "no_config").mkdir()
    (models_dir / "no_config" / MARKER).touch()
    (add_model(models_dir, "unknown_kind") / MARKER).unlink()
    add_model(models_dir, "broken", micro_f1=0.9, broken=True)
    (models_dir / "README.txt").write_text("not a model")
    broken_loader = ModelLoader(
        can_load=lambda folder: json.loads((folder / "tagging_config.json").read_text()).get("broken", False),
        load=failing_load,
    )
    with make_client(models_dir, loaders=[broken_loader, FAKE_LOADER]) as client:
        assert model_names(client) == ["good"]


def test_startup_fails_when_no_model_can_be_loaded(models_dir):
    (models_dir / "no_config").mkdir(parents=True)
    (add_model(models_dir, "unknown_kind") / MARKER).unlink()
    with pytest.raises(RuntimeError, match=r"no_config.*unknown_kind.*scripts/download_models\.py"):
        with make_client(models_dir):
            pass


def test_startup_fails_when_the_models_directory_is_missing(models_dir):
    with pytest.raises(RuntimeError, match="deployed_models.txt"):
        with make_client(models_dir):
            pass


def test_unknown_model_is_reported_before_csv_errors(client):
    files = {"file": ("titles.csv", b"id\n1\n", "text/csv")}
    response = client.post("/predict/batch/file", params={"model": "nope"}, files=files)
    assert response.status_code == 422
    assert "Unknown model" in response.json()["detail"]


def tags_of(prediction: dict) -> list[str]:
    return [t["tag"] for t in prediction["tags"] if not t["tag"].startswith("from-")]


def test_predict_uses_the_model_threshold_by_default(client):
    body = client.post("/predict", params={"model": "ml_model"}, json={"title": "Parse JSON"}).json()
    assert body["threshold"] == 0.31
    assert tags_of(body) == ["python", "json"]


def test_predict_applies_the_threshold_query_parameter(client):
    body = client.post("/predict", params={"threshold": 0.8}, json={"title": "Parse JSON"}).json()
    assert body["threshold"] == 0.8
    assert tags_of(body) == ["python"]


def test_predict_threshold_in_the_body_wins_over_the_query(client):
    body = client.post("/predict", params={"threshold": 0.8}, json={"title": "Parse JSON", "threshold": 0.5}).json()
    assert body["threshold"] == 0.5
    assert tags_of(body) == ["python", "json"]


def test_predict_batch_mixes_plain_titles_and_titles_with_their_own_threshold(client):
    titles = ["Parse JSON", {"title": "Parse JSON", "threshold": 0.8}, {"title": "Parse JSON"}]
    body = client.post("/predict/batch", params={"threshold": 0.6}, json={"titles": titles}).json()
    assert [p["title"] for p in body["predictions"]] == ["Parse JSON"] * 3
    assert [p["threshold"] for p in body["predictions"]] == [0.6, 0.8, 0.6]
    assert [tags_of(p) for p in body["predictions"]] == [["python", "json"], ["python"], ["python", "json"]]


def test_predict_batch_file_reads_the_optional_threshold_column(client):
    response = upload(client, b"title,threshold\nParse JSON,0.8\nParse JSON,\nParse JSON, 0.5 \n")
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [p["threshold"] for p in predictions] == [0.8, 0.14, 0.5]
    assert [tags_of(p) for p in predictions] == [["python"], ["python", "json"], ["python", "json"]]


def test_predict_batch_file_empty_threshold_cells_use_the_query_threshold(client):
    files = {"file": ("titles.csv", b"title,threshold\nParse JSON,\n", "text/csv")}
    body = client.post("/predict/batch/file", params={"threshold": 0.9}, files=files).json()
    assert body["predictions"][0]["threshold"] == 0.9


def test_predict_batch_file_reports_lines_with_invalid_thresholds(client):
    response = upload(client, b"title,threshold\na,0.5\nb,high\nc,1.5\nd,-0.1\n")
    assert response.status_code == 422
    assert "[3, 4, 5]" in response.json()["detail"]


@pytest.mark.parametrize(
    "path, kwargs",
    [
        ("/predict", {"json": {"title": "a"}}),
        ("/predict/batch", {"json": {"titles": ["a"]}}),
        ("/predict/batch/file", {"files": {"file": ("titles.csv", b"title\na\n", "text/csv")}}),
    ],
)
@pytest.mark.parametrize("threshold", [-0.1, 1.1, "high"])
def test_out_of_range_threshold_query_is_rejected(client, path, kwargs, threshold):
    assert client.post(path, params={"threshold": threshold}, **kwargs).status_code == 422


@pytest.mark.parametrize("body", [{"title": "a", "threshold": 2}, {"titles": [{"title": "a", "threshold": -1}]}])
def test_out_of_range_threshold_in_the_body_is_rejected(client, body):
    path = "/predict" if "title" in body else "/predict/batch"
    assert client.post(path, json=body).status_code == 422
