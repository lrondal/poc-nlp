import json
import zipfile
from pathlib import Path

import pytest

from download_models import ModelDownloadError, download_models, read_deployed_models


def write_release(releases: Path, name: str, folder_in_zip: str | None = None) -> None:
    """A fake `model-<name>/<name>.zip` release asset holding the folder `<name>/`."""
    folder_in_zip = folder_in_zip or name
    asset = releases / f"model-{name}" / f"{name}.zip"
    asset.parent.mkdir(parents=True)
    with zipfile.ZipFile(asset, "w") as zf:
        zf.writestr(f"{folder_in_zip}/tagging_config.json", json.dumps({"threshold": 0.3}))
        zf.writestr(f"{folder_in_zip}/model.joblib", b"weights")


def test_read_deployed_models_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "deployed_models.txt"
    path.write_text("# models served on Render\n\ntfidf_logreg-v1\n  logreg-20261214-1530  # best v2\n   \n")
    assert read_deployed_models(path) == ["tfidf_logreg-v1", "logreg-20261214-1530"]


def test_download_models_unzips_each_listed_model_into_its_folder(tmp_path):
    releases = tmp_path / "releases"
    write_release(releases, "tfidf_logreg-v1")
    write_release(releases, "logreg-20261214-1530")
    out = tmp_path / "models"
    download_models(["tfidf_logreg-v1", "logreg-20261214-1530"], out, base_url=releases.as_uri())
    assert sorted(p.name for p in out.iterdir()) == ["logreg-20261214-1530", "tfidf_logreg-v1"]
    assert (out / "tfidf_logreg-v1" / "model.joblib").read_bytes() == b"weights"


def test_download_models_fails_naming_the_model_and_url_when_the_release_is_missing(tmp_path):
    releases = tmp_path / "releases"
    releases.mkdir()
    with pytest.raises(ModelDownloadError, match=r"no_such_model.*model-no_such_model/no_such_model\.zip"):
        download_models(["no_such_model"], tmp_path / "models", base_url=releases.as_uri())


def test_download_models_fails_when_the_zip_does_not_hold_the_model_folder(tmp_path):
    releases = tmp_path / "releases"
    write_release(releases, "renamed", folder_in_zip="other_name")
    with pytest.raises(ModelDownloadError, match="renamed/tagging_config.json"):
        download_models(["renamed"], tmp_path / "models", base_url=releases.as_uri())
