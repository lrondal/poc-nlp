import httpx
import pytest
from test_api import MAX_BATCH_SIZE, add_model, make_client

from tag_ui.client import ApiClient, ApiRejectedError, ApiUnreachableError, api_url


@pytest.fixture
def api(tmp_path):
    """A client of the real FastAPI app, serving two fake models."""
    models_dir = tmp_path / "models"
    add_model(models_dir, "ml_model", micro_f1=0.53)
    add_model(models_dir, "dl_model", micro_f1=0.55)
    with make_client(models_dir) as http:
        yield ApiClient(str(http.base_url), http=http)


def test_list_models_returns_the_default_and_every_model(api):
    payload = api.list_models()
    assert payload["default"] == "dl_model"
    assert [m["name"] for m in payload["models"]] == ["dl_model", "ml_model"]


def test_predict_uses_the_chosen_model(api):
    result = api.predict("Parse JSON in Python", model="ml_model")
    assert result["model"] == "ml_model"
    assert [t["tag"] for t in result["tags"]] == ["python", "json", "from-ml_model"]


def test_predict_batch_keeps_the_input_order_and_uses_the_chosen_model(api):
    result = api.predict_batch(["Center a div", "Parse JSON"], model="ml_model")
    assert result["model"] == "ml_model"
    assert [p["title"] for p in result["predictions"]] == ["Center a div", "Parse JSON"]
    assert result["predictions"][0]["tags"][-1]["tag"] == "from-ml_model"


def test_predict_file_forwards_the_csv_unchanged(api):
    csv = "id,title\n1,Parse JSON\n2,Center a div\n".encode()
    result = api.predict_file(csv, "titles.csv", model="ml_model")
    assert result["model"] == "ml_model"
    assert [p["title"] for p in result["predictions"]] == ["Parse JSON", "Center a div"]


def test_an_unknown_model_is_a_rejection_carrying_the_api_detail(api):
    with pytest.raises(ApiRejectedError) as error:
        api.predict("Parse JSON", model="nope")
    assert error.value.status_code == 422
    assert "Unknown model 'nope'" in error.value.detail


def test_a_csv_without_title_column_is_a_rejection_carrying_the_api_detail(api):
    with pytest.raises(ApiRejectedError) as error:
        api.predict_file(b"name\nx\n", "titles.csv", model="ml_model")
    assert error.value.detail == "The CSV file has no 'title' column."


def test_too_many_titles_is_a_rejection_carrying_the_api_detail(api):
    with pytest.raises(ApiRejectedError) as error:
        api.predict_batch(["t"] * (MAX_BATCH_SIZE + 1), model="ml_model")
    assert "Too many titles" in error.value.detail


def test_a_pydantic_validation_error_becomes_a_readable_detail(api):
    with pytest.raises(ApiRejectedError) as error:
        api.predict("   ", model="ml_model")
    assert error.value.status_code == 422
    assert isinstance(error.value.detail, str) and error.value.detail


def test_a_connection_error_means_the_api_is_unreachable():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    url = "http://api.invalid:8000"
    client = ApiClient(url, http=httpx.Client(base_url=url, transport=httpx.MockTransport(refuse)))
    with pytest.raises(ApiUnreachableError) as error:
        client.list_models()
    assert error.value.url == url


def test_api_url_defaults_to_localhost(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    assert api_url() == "http://localhost:8000"


def test_api_url_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("API_URL", "http://api.example:9000/")
    assert api_url() == "http://api.example:9000"


def test_predict_sends_the_threshold(api):
    result = api.predict("Parse JSON", model="ml_model", threshold=0.8)
    assert result["threshold"] == 0.8
    assert [t["tag"] for t in result["tags"]] == ["python", "from-ml_model"]


def test_predict_without_threshold_uses_the_model_threshold(api):
    assert api.predict("Parse JSON", model="ml_model")["threshold"] == 0.5


def test_predict_batch_sends_each_title_threshold(api):
    result = api.predict_batch(["Parse JSON", "Parse JSON"], model="ml_model", thresholds=[0.8, None])
    assert [p["threshold"] for p in result["predictions"]] == [0.8, 0.5]
