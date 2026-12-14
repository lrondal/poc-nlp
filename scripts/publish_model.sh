#!/usr/bin/env bash
# Publish a model folder as its own GitHub release: tag `model-<name>`, single asset `<name>.zip` holding `<name>/`,
# notes from its tagging_config.json (metrics, data version, hyperparameters). Releases are never overwritten.
#
# Usage: scripts/publish_model.sh <models_dir> <name>
# Needs uv and an authenticated gh (GH_TOKEN in GitHub Actions). Run from anywhere inside the repository.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <models_dir> <name>" >&2
    exit 2
fi
models_dir=$(cd "$1" && pwd)
name=$2
folder="$models_dir/$name"
root=$(cd "$(dirname "$0")/.." && pwd)

if [ ! -f "$folder/tagging_config.json" ]; then
    echo "error: $folder/tagging_config.json not found" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
zip="$work/$name.zip"
notes="$work/notes.md"

# The zip holds the folder itself, so that unzipping into models/ gives models/<name>/
(cd "$models_dir" && uv run --project "$root" python -m zipfile -c "$zip" "$name")
uv run --project "$root" tag-train release-notes "$folder" > "$notes"

gh release create "model-$name" "$zip" --repo lrondal/poc-nlp --title "Model $name" --notes-file "$notes"
echo "Published https://github.com/lrondal/poc-nlp/releases/tag/model-$name"
