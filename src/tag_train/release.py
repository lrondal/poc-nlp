"""Release notes of a model folder: what `scripts/publish_model.sh` puts on the model's GitHub release."""

import json
from pathlib import Path

METRICS = (("micro_f1", "micro-F1"), ("macro_f1", "macro-F1"), ("p@1", "P@1"), ("r@3", "R@3"))


def _number(value: float | None, spec: str) -> str:
    return "–" if value is None else format(value, spec)


def release_notes(name: str, config: dict) -> str:
    """Markdown notes from a `tagging_config.json`; whatever the config lacks is left out."""
    lines = [f"Model `{name}`" + (f": {config['model']}." if config.get("model") else "."), ""]
    if config.get("data_version"):
        lines.append(f"- Data version: `{config['data_version']}`")
    if config.get("trained_at"):
        lines.append(f"- Trained at: {config['trained_at']}")
    if config.get("algo"):
        lines.append(f"- Algorithm: `{config['algo']}`")
    if config.get("hyperparameters"):
        lines.append("- Hyperparameters: " + ", ".join(f"`{k}={v}`" for k, v in config["hyperparameters"].items()))
    lines.append(f"- Kept tags: {len(config.get('kept_tags', []))}")
    results = config.get("test_results")
    if results:
        lines += [
            "",
            "### Test results",
            "",
            "| " + " | ".join(label for _, label in METRICS) + " | Threshold |",
            "|---" * (len(METRICS) + 1) + "|",
            "| " + " | ".join(_number(results.get(key), ".3f") for key, _ in METRICS)
            + f" | {_number(config.get('threshold'), '.2f')} |",
        ]
    lines += [
        "",
        f"Unzip `{name}.zip` into `models/`, or list `{name}` in `deployed_models.txt` to deploy it.",
    ]
    return "\n".join(lines)


def folder_release_notes(folder: Path) -> str:
    config = json.loads((folder / "tagging_config.json").read_text(encoding="utf-8"))
    return release_notes(folder.name, config)
