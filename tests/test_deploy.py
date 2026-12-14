import json

import pytest

from tag_train.cli import main
from tag_train.deploy import deploy_summary, deploy_title

NAME = "logreg-20261214-1530"
NEW = {
    "data_version": "v2",
    "algo": "logreg",
    "trained_at": "2026-12-14T15:30:00+00:00",
    "hyperparameters": {"algo": "logreg", "C": 10.0, "max_features": 50000, "ngram_max": 1},
    "threshold": 0.26,
    "test_results": {"micro_f1": 0.5251, "macro_f1": 0.458, "p@1": 0.627, "r@3": 0.619},
}
V1 = {
    "data_version": "v1",
    "algo": "logreg",
    "trained_at": "2026-11-25T10:00:00+00:00",
    "threshold": 0.3,
    "test_results": {"micro_f1": 0.4721, "macro_f1": 0.401, "p@1": 0.6, "r@3": 0.55},
}
RUN_URL = "https://github.com/lrondal/poc-nlp/actions/runs/123"
RELEASE_URL = "https://github.com/lrondal/poc-nlp/releases/tag/model-logreg-20261214-1530"


def summary(memory_mib: int | None = 312, deployed: dict | None = None) -> str:
    return deploy_summary(
        NAME, NEW, {"tfidf_logreg-v1": V1} if deployed is None else deployed,
        memory_mib=memory_mib, limit_mb=400, run_url=RUN_URL, release_url=RELEASE_URL,
    )


@pytest.mark.parametrize(
    ("memory_mib", "title"),
    [
        (312, "Deploy model logreg-20261214-1530"),
        (400, "Deploy model logreg-20261214-1530"),
        (401, "[OVER MEMORY LIMIT] Deploy model logreg-20261214-1530"),
        (None, "[MEMORY CHECK FAILED] Deploy model logreg-20261214-1530"),
    ],
    ids=["below", "at_the_limit", "above", "not_measured"],
)
def test_title_warns_when_the_memory_is_above_the_limit_or_unknown(memory_mib, title):
    assert deploy_title(NAME, memory_mib, limit_mb=400) == title


def test_summary_compares_the_new_model_with_the_deployed_models():
    body = summary()
    assert "| **`logreg-20261214-1530`** (new) | v2 | logreg | 2026-12-14 | 0.525 | 0.458 | 0.627 | 0.619 | 0.26 |" in body
    assert "| `tfidf_logreg-v1` | v1 | logreg | 2026-11-25 | 0.472 | 0.401 | 0.600 | 0.550 | 0.30 |" in body


def test_summary_gives_the_hyperparameters_of_the_new_model():
    assert "`C=10.0`, `max_features=50000`, `ngram_max=1`" in summary()


def test_summary_shows_dashes_for_what_a_deployed_config_lacks():
    assert "| `old` | – | – | – | – | – | – | – | – |" in summary(deployed={"old": {"kept_tags": ["python"]}})


@pytest.mark.parametrize(
    ("memory_mib", "line"),
    [
        (312, "312 MiB with the deployed models and the new one (limit 400 MiB): OK"),
        (433, "433 MiB with the deployed models and the new one (limit 400 MiB): **above the limit**, do not merge as is"),
        (None, "not measured: the memory check failed, see the run's logs"),
    ],
    ids=["below", "above", "not_measured"],
)
def test_summary_gives_the_memory_measurement_against_the_limit(memory_mib, line):
    assert line in summary(memory_mib)


def test_summary_links_the_run_and_the_release():
    body = summary()
    assert f"[workflow run]({RUN_URL})" in body
    assert f"[release `model-{NAME}`]({RELEASE_URL})" in body


def _model_folder(parent, name: str, config: dict):
    folder = parent / name
    folder.mkdir(parents=True)
    (folder / "tagging_config.json").write_text(json.dumps(config))
    return folder


def deploy_summary_command(tmp_path, *options: str) -> list[str]:
    new = _model_folder(tmp_path / "trained", NAME, NEW)
    _model_folder(tmp_path / "deployed", "tfidf_logreg-v1", V1)
    return [
        "deploy-summary", str(new), "--deployed-dir", str(tmp_path / "deployed"), "--memory-limit-mb", "400",
        "--run-url", RUN_URL, "--release-url", RELEASE_URL, *options,
    ]


def test_deploy_summary_command_prints_the_summary_of_a_model_folder(tmp_path, capsys):
    main(deploy_summary_command(tmp_path, "--memory-mib", "312"))
    assert capsys.readouterr().out == summary(312) + "\n"


def test_deploy_summary_command_prints_the_title_with_title(tmp_path, capsys):
    main(deploy_summary_command(tmp_path, "--memory-mib", "433", "--title"))
    assert capsys.readouterr().out == f"[OVER MEMORY LIMIT] Deploy model {NAME}\n"


def test_deploy_summary_command_treats_an_empty_memory_as_not_measured(tmp_path, capsys):
    main(deploy_summary_command(tmp_path, "--memory-mib", "", "--title"))
    assert capsys.readouterr().out.startswith("[MEMORY CHECK FAILED]")
