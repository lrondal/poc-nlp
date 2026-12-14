"""Smoke tests of the Streamlit app, driven through AppTest with a fake API client (no HTTP, no model)."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tag_ui.client import ApiRejectedError, ApiUnreachableError

MODELS = {
    "default": "dl_model",
    "models": [
        {
            "name": "dl_model",
            "description": "Fine-tuned DistilBERT",
            "threshold": 0.14,
            "kept_tags": 120,
            "test_results": {"micro_f1": 0.551, "macro_f1": 0.42, "p@1": 0.71, "r@3": 0.66},
            "data_version": None,
            "trained_at": None,
            "algo": None,
            "is_default": True,
        },
        {
            "name": "ml_model",
            "description": "TF-IDF + logistic regression",
            "threshold": 0.31,
            "kept_tags": 120,
            "test_results": {"micro_f1": 0.53, "macro_f1": 0.4, "p@1": 0.7, "r@3": 0.6},
            "data_version": "v1",
            "trained_at": "2026-12-08T15:27:32+00:00",
            "algo": "logreg",
            "is_default": False,
        },
    ],
}


class FakeApiClient:
    """Answers like the API: `python` for every title, `json` when the title mentions it. Records the calls."""

    base_url = "http://fake-api:8000"

    def __init__(self, models=MODELS, error: Exception | None = None):
        self.models = models
        self.error = error
        self.calls: list[tuple] = []

    def list_models(self):
        if isinstance(self.error, ApiUnreachableError):
            raise self.error
        return self.models

    @staticmethod
    def _tags(title):
        return [{"tag": "python", "score": 0.912}] + ([{"tag": "json", "score": 0.72}] if "json" in title.lower() else [])

    def _answer(self, call):
        self.calls.append(call)
        if self.error:
            raise self.error

    def predict(self, title, model, threshold=None):
        self._answer(("predict", title, model, threshold))
        return {"model": model, "title": title, "threshold": threshold, "tags": self._tags(title)}

    def predict_batch(self, titles, model, thresholds=None):
        self._answer(("predict_batch", titles, model, thresholds))
        thresholds = [0.14 if th is None else th for th in thresholds or [None] * len(titles)]
        return {
            "model": model,
            "predictions": [{"title": t, "threshold": th, "tags": self._tags(t)} for t, th in zip(titles, thresholds)],
        }

    def predict_file(self, content, filename, model):
        self._answer(("predict_file", filename, model))
        return {"model": model, "predictions": []}


def app_script(client):
    from tag_ui.app import render

    render(client)


@pytest.fixture(autouse=True)
def fresh_model_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def run_app(client) -> AppTest:
    return AppTest.from_function(app_script, kwargs={"client": client}, default_timeout=30).run()


def shown_text(at: AppTest) -> str:
    return "\n".join(str(e.value) for kind in ("markdown", "caption", "error", "info") for e in getattr(at, kind))


def test_the_dropdown_lists_the_api_models_with_the_default_preselected():
    at = run_app(FakeApiClient())
    dropdown = at.sidebar.selectbox[0]
    assert dropdown.options == [
        "dl_model (micro-F1 0.551)",
        "ml_model (micro-F1 0.530 · data v1 · 2026-12-08 · logreg)",
    ]
    assert dropdown.value == "dl_model"
    assert "Fine-tuned DistilBERT" in shown_text(at)


def test_a_single_title_shows_its_predicted_tags_and_the_model_name():
    client = FakeApiClient()
    at = run_app(client)
    at.text_input(key="single_title").input("Parse JSON in Python")
    at.button(key="predict_single").click().run()
    text = shown_text(at)
    assert "dl_model" in text
    assert "python" in text and "json" in text
    assert client.calls == [("predict", "Parse JSON in Python", "dl_model", 0.14)]


def test_several_titles_show_a_table_in_input_order_without_blank_lines():
    client = FakeApiClient()
    at = run_app(client)
    at.text_area(key="several_titles").input("Center a div\n\n  Parse JSON | 0.6 \n")
    at.button(key="predict_several").click().run()
    assert client.calls == [("predict_batch", ["Center a div", "Parse JSON"], "dl_model", [None, 0.6])]
    table = at.dataframe[0].value
    assert table.to_dict("records") == [
        {"title": "Center a div", "threshold": 0.14, "predicted tags": "python (0.91)"},
        {"title": "Parse JSON", "threshold": 0.6, "predicted tags": "python (0.91), json (0.72)"},
    ]
    assert "dl_model" in shown_text(at)


def test_the_selected_model_is_sent_to_the_api():
    client = FakeApiClient()
    at = run_app(client)
    at.sidebar.selectbox[0].select("ml_model").run()
    at.text_input(key="single_title").input("Parse JSON")
    at.button(key="predict_single").click().run()
    assert client.calls == [("predict", "Parse JSON", "ml_model", 0.31)]
    assert "TF-IDF + logistic regression" in shown_text(at)


def test_the_model_details_show_its_data_version_training_date_and_algorithm():
    at = run_app(FakeApiClient())
    assert "Data version" not in shown_text(at)  # the default model has no metadata: nothing shown
    at.sidebar.selectbox[0].select("ml_model").run()
    text = shown_text(at)
    assert "Data version: v1" in text
    assert "Trained on: 2026-12-08" in text
    assert "Algorithm: logreg" in text


def test_an_api_rejection_shows_its_detail():
    client = FakeApiClient(error=ApiRejectedError(422, "Too many titles: 60 (max 50 per request)."))
    at = run_app(client)
    at.text_area(key="several_titles").input("a\nb")
    at.button(key="predict_several").click().run()
    assert any("Too many titles: 60 (max 50 per request)." in e.value for e in at.error)
    assert not at.dataframe


def test_an_unreachable_api_shows_the_url_and_how_to_start_it_without_a_dropdown():
    client = FakeApiClient(error=ApiUnreachableError("http://fake-api:8000", "connection refused"))
    at = run_app(client)
    errors = " ".join(e.value for e in at.error)
    assert "http://fake-api:8000" in errors
    assert "uv run uvicorn tag_api.main:app" in errors
    assert not at.sidebar.selectbox
    assert at.text_input(key="single_title").disabled
    assert at.button(key="predict_single").disabled


def test_an_empty_model_list_disables_the_inputs():
    at = run_app(FakeApiClient(models={"default": None, "models": []}))
    assert at.error
    assert not at.sidebar.selectbox
    assert at.text_input(key="single_title").disabled
    assert at.text_area(key="several_titles").disabled
    assert at.button(key="predict_single").disabled
    assert at.button(key="predict_several").disabled
    assert at.button(key="predict_file").disabled


def test_the_threshold_slider_starts_at_the_model_threshold_and_is_sent_to_the_api():
    client = FakeApiClient()
    at = run_app(client)
    assert at.slider(key="single_threshold_dl_model").value == 0.14
    at.slider(key="single_threshold_dl_model").set_value(0.5)
    at.text_input(key="single_title").input("Parse JSON")
    at.button(key="predict_single").click().run()
    assert client.calls == [("predict", "Parse JSON", "dl_model", 0.5)]
    assert "Decision threshold: 0.50" in shown_text(at)


def test_the_threshold_slider_follows_the_selected_model():
    at = run_app(FakeApiClient())
    at.sidebar.selectbox[0].select("ml_model").run()
    assert at.slider(key="single_threshold_ml_model").value == 0.31


def test_the_blocky_theme_is_injected_in_the_page():
    at = run_app(FakeApiClient())
    styles = " ".join(str(h.proto.body) for h in at.get("html"))
    assert "<style>" in styles and "Press Start 2P" in styles
