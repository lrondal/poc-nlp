import json
import random
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from tag_api.registry import DEFAULT_LOADERS, load_models
from tag_train import training
from tag_train.cli import main

ALGOS = ["logreg", "linearsvc", "complementnb"]
TAGS = ["python", "javascript", "sql"]  # tags.json, deliberately not in alphabetical order
WORDS = {
    "python": ["python", "list", "dict", "pandas", "django", "comprehension"],
    "javascript": ["javascript", "dom", "promise", "react", "node", "async"],
    "sql": ["sql", "join", "query", "table", "select", "index"],
}
SOURCES = ["v1", "course", "hf"]
SCHEMA = ["post_id", "tag_name", "tag_id", "tag_position", "title", "source"]


def _rows(n_posts: int, first_id: int, rng: random.Random) -> list[dict]:
    """`n_posts` posts spread over the three sources, each with one or two kept tags and sometimes a tag that is
    not in tags.json."""
    rows = []
    for i in range(n_posts):
        post_id, source = first_id + i, SOURCES[i % len(SOURCES)]
        tags = [TAGS[i % len(TAGS)]] + ([TAGS[(i + 1) % len(TAGS)]] if i % 4 == 0 else [])
        title = " ".join(rng.choice(WORDS[tag]) for tag in tags for _ in range(3))
        tags += ["rare-tag"] if i % 5 == 0 else []
        for position, tag in enumerate(tags):
            rows.append(
                {"post_id": post_id, "tag_name": tag, "tag_id": pd.NA, "tag_position": position,
                 "title": title, "source": source}
            )
    return rows


def write_dataset(folder: Path, n_train: int = 120, n_test: int = 33) -> Path:
    """A tiny dataset in the data-v2 format: train.csv, test.csv, tags.json and manifest.json."""
    rng = random.Random(0)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_rows(n_train, 1, rng), columns=SCHEMA).to_csv(folder / "train.csv", index=False)
    pd.DataFrame(_rows(n_test, 10_000, rng), columns=SCHEMA).to_csv(folder / "test.csv", index=False)
    (folder / "tags.json").write_text(json.dumps(TAGS))
    (folder / "manifest.json").write_text(json.dumps({"data_version": "v2", "seed": 42, "tags": TAGS}))
    return folder


@pytest.fixture
def data_dir(tmp_path):
    return write_dataset(tmp_path / "data")


def train(data_dir: Path, out: Path, *options: str) -> None:
    main(["train", "--data", str(data_dir), "--out", str(out), *options])


@pytest.mark.parametrize("algo", ALGOS)
def test_trained_model_is_loaded_by_the_api_and_predicts_only_kept_tags(data_dir, tmp_path, algo):
    out = tmp_path / "models"
    train(data_dir, out, "--algo", algo)

    [model] = load_models(out, DEFAULT_LOADERS)
    assert model.predictor.kept_tags == TAGS
    predicted = model.predictor.predict(["python dict comprehension", "react promise async", "join table query"])
    assert [tags[0].tag for tags in predicted] == ["python", "javascript", "sql"]
    assert {tag.tag for tags in predicted for tag in tags} <= set(TAGS)


def only_model_folder(out: Path) -> Path:
    [folder] = [p for p in out.iterdir() if p.is_dir()]
    return folder


def test_model_folder_is_named_after_algo_suffix_and_utc_start_time(data_dir, tmp_path):
    before = datetime.now(UTC).replace(second=0, microsecond=0)
    train(data_dir, tmp_path / "models", "--algo", "logreg", "--suffix", "bigrams", "--ngram-max", "2")
    after = datetime.now(UTC)

    name = only_model_folder(tmp_path / "models").name
    match = re.fullmatch(r"logreg-bigrams-(\d{8}-\d{4})", name)
    assert match
    assert before <= datetime.strptime(match[1], "%Y%m%d-%H%M").replace(tzinfo=UTC) <= after


def test_model_name_has_no_suffix_part_without_suffix(data_dir, tmp_path):
    train(data_dir, tmp_path / "models", "--algo", "complementnb")
    assert re.fullmatch(r"complementnb-\d{8}-\d{4}", only_model_folder(tmp_path / "models").name)


def test_tagging_config_records_data_version_date_algo_hyperparameters_and_test_results(data_dir, tmp_path):
    train(data_dir, tmp_path / "models", "--algo", "linearsvc", "--C", "0.5", "--max-features", "1000")

    config = json.loads((only_model_folder(tmp_path / "models") / "tagging_config.json").read_text())
    assert config["data_version"] == "v2"
    assert datetime.fromisoformat(config["trained_at"]).utcoffset() == timedelta(0)
    assert config["algo"] == "linearsvc"
    assert config["hyperparameters"] == {
        "algo": "linearsvc", "train_size": 0, "max_features": 1000, "ngram_max": 1, "C": 0.5, "seed": 42
    }
    assert config["kept_tags"] == TAGS
    assert 0 < config["threshold"] < 1
    assert set(config["test_results"]) >= {"micro_f1", "macro_f1", "p@1", "r@3"}
    assert config["test_results"]["threshold"] == config["threshold"]


def test_threshold_is_tuned_on_validation_posts_never_on_test_posts(data_dir, tmp_path, monkeypatch):
    searched = []
    original = training.tune_threshold

    def spy(y_true, scores):
        searched.append(len(y_true))
        return original(y_true, scores)

    monkeypatch.setattr(training, "tune_threshold", spy)
    train(data_dir, tmp_path / "models", "--algo", "logreg")

    # 120 training posts: 12 are held out for validation; test.csv has 33 posts
    assert searched == [12]


def test_train_size_samples_that_many_training_posts(data_dir, tmp_path):
    train(data_dir, tmp_path / "models", "--algo", "logreg", "--train-size", "60")
    metrics = json.loads((only_model_folder(tmp_path / "models") / "metrics.json").read_text())
    assert metrics["posts"] == {"fit": 54, "validation": 6, "test": 33}


def test_metrics_json_holds_the_name_and_test_metrics_that_are_printed(data_dir, tmp_path, capsys):
    train(data_dir, tmp_path / "models", "--algo", "logreg")

    folder = only_model_folder(tmp_path / "models")
    metrics = json.loads((folder / "metrics.json").read_text())
    config = json.loads((folder / "tagging_config.json").read_text())
    assert metrics["name"] == folder.name
    assert metrics["test_results"] == config["test_results"]
    printed = capsys.readouterr().out
    assert folder.name in printed
    assert folder.as_posix() in printed
    assert f"{metrics['test_results']['micro_f1']:.3f}" in printed


@pytest.mark.parametrize(
    "options",
    [["--algo", "complementnb", "--C", "1"], ["--algo", "logreg", "--alpha", "1"], ["--algo", "logreg", "--C", "1", "--alpha", "1"]],
    ids=["C_for_complementnb", "alpha_for_logreg", "both"],
)
def test_regularisation_option_must_match_the_algo(data_dir, tmp_path, options):
    with pytest.raises(SystemExit):
        train(data_dir, tmp_path / "models", *options)
    assert not (tmp_path / "models").exists()


def test_data_version_defaults_to_v2_for_the_published_manifest_without_it(data_dir, tmp_path):
    (data_dir / "manifest.json").write_text(json.dumps({"seed": 42, "tags": TAGS}))
    train(data_dir, tmp_path / "models", "--algo", "complementnb")
    config = json.loads((only_model_folder(tmp_path / "models") / "tagging_config.json").read_text())
    assert config["data_version"] == "v2"


def test_data_version_is_read_from_the_manifest(data_dir, tmp_path):
    (data_dir / "manifest.json").write_text(json.dumps({"data_version": "v3", "seed": 42, "tags": TAGS}))
    train(data_dir, tmp_path / "models", "--algo", "complementnb")
    config = json.loads((only_model_folder(tmp_path / "models") / "tagging_config.json").read_text())
    assert config["data_version"] == "v3"


@pytest.mark.parametrize("suffix", ["two words", "a/b", "-leading-dash", "x" * 41, "quo'te", "a..b"])
def test_suffix_must_be_usable_in_a_release_tag_and_a_branch_name(data_dir, tmp_path, suffix):
    with pytest.raises(SystemExit):
        train(data_dir, tmp_path / "models", "--algo", "logreg", "--suffix", suffix)
    assert not (tmp_path / "models").exists()
