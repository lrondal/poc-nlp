"""Pure helpers turning user input and API payloads into what the interface shows. No Streamlit call here."""

from dataclasses import dataclass

import pandas as pd

TITLE_COLUMN = "title"
THRESHOLD_COLUMN = "threshold"
TAGS_COLUMN = "predicted tags"
THRESHOLD_SEPARATOR = "|"


@dataclass(frozen=True)
class TitleLine:
    title: str
    threshold: float | None  # None: the model's own threshold


def parse_line(line: str) -> TitleLine:
    """`title` or `title | threshold`. When what follows the last `|` is not a number, it is part of the title.
    The API checks that the threshold is between 0 and 1."""
    title, sep, tail = line.rpartition(THRESHOLD_SEPARATOR)
    if sep and title.strip():
        try:
            return TitleLine(title.strip(), float(tail.strip()))
        except ValueError:
            pass
    return TitleLine(line.strip(), None)


def parse_titles(text: str) -> list[TitleLine]:
    """One title per line, optionally followed by `| threshold`: spaces stripped, blank lines dropped."""
    return [parse_line(line) for line in text.splitlines() if line.strip()]


def format_tags(tags: list[dict]) -> str:
    """Predicted tags as `python (0.91), json (0.72)`, in the API's order (best first)."""
    return ", ".join(f"{t['tag']} ({t['score']:.2f})" for t in tags)


def results_table(predictions: list[dict]) -> pd.DataFrame:
    """One row per title, in the API's order (which is the input order), with the threshold applied to it."""
    return pd.DataFrame(
        [
            {TITLE_COLUMN: p["title"], THRESHOLD_COLUMN: p["threshold"], TAGS_COLUMN: format_tags(p["tags"])}
            for p in predictions
        ],
        columns=[TITLE_COLUMN, THRESHOLD_COLUMN, TAGS_COLUMN],
    )


def table_to_csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


@dataclass(frozen=True)
class ModelChoices:
    names: list[str]  # in the API's order, best first
    labels: dict[str, str]
    default_index: int  # position of the API's default model in `names`

    def label(self, name: str) -> str:
        return self.labels[name]


SUMMARY_SEPARATOR = " · "


def training_date(model: dict) -> str | None:
    """The date part of the model's ISO 8601 `trained_at`, e.g. `2026-12-08`."""
    return model.get("trained_at") and model["trained_at"][:10]


def model_metadata_lines(model: dict) -> list[str]:
    """`Data version: v1`, `Trained on: 2026-12-08`, `Algorithm: logreg`, for the fields the model has."""
    fields = (
        ("Data version", model.get("data_version")),
        ("Trained on", training_date(model)),
        ("Algorithm", model.get("algo")),
    )
    return [f"{label}: {value}" for label, value in fields if value]


def model_summary(model: dict) -> str:
    """`micro-F1 0.532 · data v1 · 2026-12-08 · logreg` from a `GET /models` entry, missing fields left out."""
    micro_f1 = (model.get("test_results") or {}).get("micro_f1")
    parts = [
        None if micro_f1 is None else f"micro-F1 {micro_f1:.3f}",
        model.get("data_version") and f"data {model['data_version']}",
        training_date(model),
        model.get("algo"),
    ]
    return SUMMARY_SEPARATOR.join(part for part in parts if part)


def model_label(model: dict) -> str:
    summary = model_summary(model)
    return f"{model['name']} ({summary})" if summary else model["name"]


def model_choices(models_payload: dict) -> ModelChoices:
    """Dropdown entries from the `GET /models` payload, with the API's default model preselected."""
    names = [m["name"] for m in models_payload["models"]]
    return ModelChoices(
        names=names,
        labels={m["name"]: model_label(m) for m in models_payload["models"]},
        default_index=names.index(models_payload["default"]),
    )
