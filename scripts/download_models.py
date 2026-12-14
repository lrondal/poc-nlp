"""Download the models listed in `deployed_models.txt` from their GitHub releases and unzip them.

Each model `<name>` is published on release `model-<name>` as `<name>.zip`, which holds the folder `<name>/`.
Standard library only: the Dockerfile runs it before any dependency is installed.

Usage: python scripts/download_models.py [deployed_models.txt] [models_dir]
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RELEASES_URL = "https://github.com/lrondal/poc-nlp/releases/download"
DEFAULT_LIST = Path("deployed_models.txt")
DEFAULT_OUT = Path("models")
TIMEOUT_SECONDS = 120  # a stalled download fails the build instead of hanging it


class ModelDownloadError(RuntimeError):
    pass


def read_deployed_models(path: Path) -> list[str]:
    """One model name per line; `#` starts a comment, blank lines are ignored."""
    lines = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line]


def model_url(name: str, base_url: str = RELEASES_URL) -> str:
    return f"{base_url}/model-{name}/{name}.zip"


def download_model(name: str, out_dir: Path, base_url: str = RELEASES_URL) -> Path:
    url = model_url(name, base_url)
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
    except (OSError, zipfile.BadZipFile) as e:  # URLError and timeouts are OSErrors
        raise ModelDownloadError(f"Cannot download model '{name}' from {url}: {e}") from e
    archive.extractall(out_dir)
    folder = out_dir / name
    if not (folder / "tagging_config.json").is_file():
        raise ModelDownloadError(f"{url} does not hold the folder {name}/tagging_config.json")
    return folder


def download_models(names: list[str], out_dir: Path, base_url: str = RELEASES_URL) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [download_model(name, out_dir, base_url) for name in names]


def main(argv: list[str]) -> int:
    list_path = Path(argv[0]) if argv else DEFAULT_LIST
    out_dir = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    names = read_deployed_models(list_path)
    if not names:
        print(f"error: {list_path} lists no model", file=sys.stderr)
        return 1
    try:
        for folder in download_models(names, out_dir):
            print(f"Downloaded {folder.as_posix()}")
    except ModelDownloadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
