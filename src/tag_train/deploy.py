"""Title and description of the PR that deploys a newly trained model, also written to the training job's summary."""

from pathlib import Path

from tag_train.release import METRICS, hyperparameter_list, metric_cells, read_config


def _memory_verdict(memory_mib: int | None, limit_mb: int) -> str:
    """"unmeasured" (the memory check failed before measuring), "over" the limit or "ok"."""
    if memory_mib is None:
        return "unmeasured"
    return "over" if memory_mib > limit_mb else "ok"


TITLE_PREFIXES = {"unmeasured": "[MEMORY CHECK FAILED] ", "over": "[OVER MEMORY LIMIT] ", "ok": ""}


def deploy_title(name: str, memory_mib: int | None, limit_mb: int) -> str:
    """`Deploy model <name>`, prefixed with a warning when the memory check failed or measured too much."""
    return TITLE_PREFIXES[_memory_verdict(memory_mib, limit_mb)] + f"Deploy model {name}"


def _row(label: str, config: dict) -> str:
    cells = [
        label,
        config.get("data_version") or "–",
        config.get("algo") or "–",
        (config.get("trained_at") or "–")[:10],  # the date of the ISO 8601 timestamp
        *metric_cells(config),
    ]
    return "| " + " | ".join(cells) + " |"


def _memory_line(memory_mib: int | None, limit_mb: int) -> str:
    verdict = _memory_verdict(memory_mib, limit_mb)
    if verdict == "unmeasured":
        return "not measured: the memory check failed, see the run's logs"
    measured = f"{memory_mib} MiB with the deployed models and the new one (limit {limit_mb} MiB)"
    return f"{measured}: OK" if verdict == "ok" else f"{measured}: **above the limit**, do not merge as is"


def deploy_summary(
    name: str,
    config: dict,
    deployed: dict[str, dict],
    *,
    memory_mib: int | None,
    limit_mb: int,
    run_url: str,
    release_url: str,
) -> str:
    """Markdown comparing the new model (`config`, its `tagging_config.json`) with the deployed models (name to
    `tagging_config.json`), with the memory measurement and links to the run and the model release."""
    hyperparameters = {k: v for k, v in (config.get("hyperparameters") or {}).items() if k != "algo"}
    lines = [
        f"Adds `{name}` to `deployed_models.txt`. Merging this PR redeploys Render with it.",
        "",
        "### Test results",
        "",
        "| Model | Data | Algorithm | Trained | " + " | ".join(label for _, label in METRICS) + " | Threshold |",
        "|---" * (len(METRICS) + 5) + "|",
        _row(f"**`{name}`** (new)", config),
        *(_row(f"`{deployed_name}`", deployed_config) for deployed_name, deployed_config in deployed.items()),
        "",
        "Scores are only comparable between models of the same data version.",
    ]
    if hyperparameters:
        lines += ["", "Hyperparameters: " + hyperparameter_list(hyperparameters)]
    lines += [
        "",
        "### Memory (Render Free: 512 MB)",
        "",
        "API resident memory: " + _memory_line(memory_mib, limit_mb),
        "",
        "### Links",
        "",
        f"- [workflow run]({run_url})",
        f"- [release `model-{name}`]({release_url})",
    ]
    return "\n".join(lines)


def read_deployed_configs(deployed_dir: Path) -> dict[str, dict]:
    """Model name to `tagging_config.json` of each model folder in `deployed_dir`, by name."""
    folders = sorted(path.parent for path in deployed_dir.glob("*/tagging_config.json"))
    return {folder.name: read_config(folder) for folder in folders}
