"""Streamlit web interface to test the tag-prediction models. It only talks to the prediction API.

Start the API first (uv run uvicorn tag_api.main:app), then: uv run streamlit run src/tag_ui/app.py
"""

import pandas as pd
import streamlit as st

from tag_ui.client import ApiClient, ApiRejectedError, ApiUnreachableError, api_url
from tag_ui.theme import apply_theme
from tag_ui.views import ModelChoices, model_choices, parse_titles, results_table, table_to_csv

START_API_COMMAND = "uv run uvicorn tag_api.main:app"
CSV_PREVIEW_ROWS = 5
METRIC_LABELS = {"micro_f1": "micro-F1", "macro_f1": "macro-F1", "p@1": "P@1", "r@3": "R@3"}


@st.cache_data(show_spinner="Loading the models from the API…")
def fetch_models(_client, base_url: str) -> dict:
    """The `GET /models` payload, cached per API address until "Refresh" is clicked."""
    return _client.list_models()


def unreachable_message(error: ApiUnreachableError) -> str:
    return (
        f"The API cannot be reached at {error.url}. Start it with `{START_API_COMMAND}` "
        "(or set `API_URL` to its address), then click \"Refresh models\"."
    )


def load_choices(client) -> tuple[dict, ModelChoices] | None:
    """The models payload and its dropdown entries, or None (with an error shown) when no model can be used."""
    try:
        payload = fetch_models(client, client.base_url)
    except ApiUnreachableError as e:
        st.error(unreachable_message(e))
        return None
    except ApiRejectedError as e:
        st.error(f"The API could not list its models ({e.status_code}): {e.detail}")
        return None
    if not payload.get("models"):
        st.error("The API has no model loaded, so no tags can be predicted. Check its models directory.")
        return None
    return payload, model_choices(payload)


def show_model_details(model: dict) -> None:
    st.markdown(f"**{model['description']}**")
    lines = [f"Decision threshold: {model['threshold']:.2f}", f"Kept tags: {model['kept_tags']}"]
    lines += [
        f"{label}: {value}"
        for label, value in (
            ("Data version", model.get("data_version")),
            ("Trained on", (model.get("trained_at") or "")[:10]),  # the date part of the ISO 8601 timestamp
            ("Algorithm", model.get("algo")),
        )
        if value
    ]
    st.markdown("  \n".join(lines))
    results = model.get("test_results")
    if not results:
        st.caption("No test metrics for this model.")
        return
    st.markdown(
        "Test metrics:  \n"
        + "  \n".join(f"{METRIC_LABELS.get(k, k)}: {v:.3f}" for k, v in results.items() if k in METRIC_LABELS)
    )


def model_sidebar(client) -> dict | None:
    """The sidebar: model dropdown and the selected model's details. Returns the selected model, or None."""
    with st.sidebar:
        st.header("Model")
        if st.button("Refresh models"):
            fetch_models.clear()
        loaded = load_choices(client)
        if loaded is None:
            return None
        payload, choices = loaded
        name = st.selectbox(
            "Model that predicts the tags",
            choices.names,
            index=choices.default_index,
            format_func=choices.label,
        )
        model = next(m for m in payload["models"] if m["name"] == name)
        show_model_details(model)
        return model


def call_api(request):
    """Runs one API call, showing its error instead of raising. Returns None on error."""
    try:
        with st.spinner("Predicting tags…"):
            return request()
    except ApiRejectedError as e:
        st.error(f"The API rejected the request: {e.detail}")
    except ApiUnreachableError as e:
        st.error(unreachable_message(e))
    return None


def show_model_name(result: dict) -> None:
    st.markdown(f"Predicted tags by model **{result['model']}**")


def show_single(result: dict) -> None:
    show_model_name(result)
    st.caption(f"Decision threshold: {result['threshold']:.2f}")
    for tag in result["tags"]:  # best first
        st.badge(tag["tag"])
        st.progress(min(max(tag["score"], 0.0), 1.0), text=f"tag score {tag['score']:.2f}")


def show_table(result: dict, key: str) -> None:
    show_model_name(result)
    table = results_table(result["predictions"])
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Download as CSV",
        table_to_csv(table),
        file_name="predicted_tags.csv",
        mime="text/csv",
        key=f"download_{key}",
        on_click="ignore",
    )


def single_title_tab(client, model: dict | None) -> None:
    disabled = model is None
    with st.form("single_form", border=False):
        title = st.text_input("Title", key="single_title", disabled=disabled, placeholder="How do I parse JSON in Python?")
        threshold = st.slider(
            "Decision threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(model["threshold"]) if model else 0.5,
            step=0.01,
            key=f"single_threshold_{model['name'] if model else ''}",  # back to the model's own one on a model change
            disabled=disabled,
            help="Tags whose tag score reaches it are predicted (at most 5, at least the best one). "
            "Starts at the selected model's own threshold.",
        )
        submitted = st.form_submit_button("Predict tags", key="predict_single", disabled=disabled)
    if submitted and not disabled:
        result = call_api(lambda: client.predict(title, model=model["name"], threshold=threshold))
        if result:
            show_single(result)


def several_titles_tab(client, model: dict | None) -> None:
    disabled = model is None
    st.caption(
        "One title per line. To give a title its own decision threshold, end its line with `| 0.3`; "
        "otherwise the model's own threshold applies."
    )
    with st.form("several_form", border=False):
        text = st.text_area("Titles, one per line", key="several_titles", disabled=disabled, height=200)
        submitted = st.form_submit_button("Predict tags", key="predict_several", disabled=disabled)
    if submitted and not disabled:
        lines = parse_titles(text)
        titles, thresholds = [line.title for line in lines], [line.threshold for line in lines]
        result = call_api(lambda: client.predict_batch(titles, model=model["name"], thresholds=thresholds))
        if result:
            show_table(result, "several")


def csv_preview(file) -> None:
    """The first rows, read locally for display only: the API validates the file."""
    try:
        preview = pd.read_csv(file, nrows=CSV_PREVIEW_ROWS, dtype=str, keep_default_na=False)
    except Exception as e:  # any unreadable file: the API will report the real error
        st.warning(f"No preview for this file: {e}")
        return
    finally:
        file.seek(0)
    st.caption(f"First rows of {file.name}")
    st.dataframe(preview, hide_index=True, width="stretch")


def csv_file_tab(client, model: dict | None) -> None:
    disabled = model is None
    st.caption(
        "A UTF-8 CSV file with a `title` column and an optional `threshold` column (a number between 0 and 1; "
        "empty: the model's own threshold). Other columns are ignored."
    )
    file = st.file_uploader("CSV file", type=["csv"], key="csv_file", disabled=disabled)
    if file is not None:
        csv_preview(file)
    clicked = st.button("Predict tags", key="predict_file", disabled=disabled or file is None)
    if clicked and file is not None and not disabled:
        result = call_api(lambda: client.predict_file(file.getvalue(), file.name, model=model["name"]))
        if result:
            show_table(result, "file")


def render(client) -> None:
    st.set_page_config(page_title="Stack Overflow tag prediction", page_icon="⛏️")
    apply_theme()
    st.title("⛏️ Stack Overflow tag prediction")
    st.caption("Paste titles of Stack Overflow posts and get their predicted tags from the model of your choice.")
    model = model_sidebar(client)
    single, several, csv_file = st.tabs(["Single title", "Several titles", "CSV file"])
    with single:
        single_title_tab(client, model)
    with several:
        several_titles_tab(client, model)
    with csv_file:
        csv_file_tab(client, model)


if __name__ == "__main__":
    render(ApiClient(api_url()))
