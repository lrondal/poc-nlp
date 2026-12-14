import json

from tag_train.cli import main
from tag_train.release import release_notes

V2_CONFIG = {
    "model": "TF-IDF (word n-grams) + One-vs-Rest LogisticRegression",
    "kept_tags": ["python", "json"],
    "threshold": 0.26,
    "data_version": "v2",
    "trained_at": "2026-12-14T15:30:00+00:00",
    "algo": "logreg",
    "hyperparameters": {"C": 10, "max_features": 50000, "ngram_max": 1},
    "test_results": {"micro_f1": 0.5251, "macro_f1": 0.458, "p@1": 0.627, "r@3": 0.619},
}


def test_release_notes_give_the_metrics_data_version_and_hyperparameters():
    notes = release_notes("logreg-20261214-1530", V2_CONFIG)
    assert "`logreg-20261214-1530`" in notes
    assert "| 0.525 | 0.458 | 0.627 | 0.619 | 0.26 |" in notes
    assert "Data version: `v2`" in notes
    assert "Trained at: 2026-12-14T15:30:00+00:00" in notes
    assert "Algorithm: `logreg`" in notes
    assert "`C=10`, `max_features=50000`, `ngram_max=1`" in notes
    assert "Kept tags: 2" in notes


def test_release_notes_leave_out_what_the_config_lacks():
    notes = release_notes("old_model", {"kept_tags": ["python"], "threshold": 0.5})
    assert "Kept tags: 1" in notes
    assert "Data version" not in notes and "micro-F1" not in notes and "Hyperparameters" not in notes


def test_release_notes_show_a_dash_for_a_missing_metric_or_threshold():
    notes = release_notes("partial", {"kept_tags": ["python"], "test_results": {"micro_f1": 0.5}})
    assert "| 0.500 | – | – | – | – |" in notes


def test_release_notes_command_prints_the_notes_of_a_model_folder(tmp_path, capsys):
    folder = tmp_path / "logreg-20261214-1530"
    folder.mkdir()
    (folder / "tagging_config.json").write_text(json.dumps(V2_CONFIG))
    main(["release-notes", str(folder)])
    assert capsys.readouterr().out == release_notes("logreg-20261214-1530", V2_CONFIG) + "\n"
