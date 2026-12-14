"""`tag-train` command line: `tag-train prepare-data` builds the `data-v2` dataset, `tag-train train` trains a model
on it, `tag-train release-notes` writes the notes of a model's GitHub release and `tag-train deploy-summary` the title
or description of the PR that deploys it."""

import argparse
import json
from pathlib import Path

from tag_train.dataset import Source, prepare_data, read_course, read_v1

V1_PATH = Path("data/stackoverflow_posts.csv")
COURSE_PATH = Path("data/stackoverflow_questions.csv")
SO_LICENCE = "CC BY-SA (Stack Overflow content)"


def _prepare_data(args: argparse.Namespace) -> None:
    from tag_train.hf import load_hf_source

    sources = [
        Source("v1", read_v1(args.v1), origin=args.v1.as_posix(), revision=None, licence=SO_LICENCE),
        Source(
            "course",
            read_course(args.course),
            origin=f"{args.course.as_posix()} (provided by the course, on Moodle)",
            revision=None,
            licence=SO_LICENCE,
        ),
        load_hf_source(),
    ]
    manifest = prepare_data(sources, args.out, size=args.size, n_tags=args.n_tags, seed=args.seed)
    print(json.dumps({key: manifest[key] for key in ("sources", "files")}, indent=2))


def _train(args: argparse.Namespace) -> None:
    from tag_train.training import TrainOptions, train

    options = TrainOptions(
        algo=args.algo,
        suffix=args.suffix,
        train_size=args.train_size,
        max_features=args.max_features,
        ngram_max=args.ngram_max,
        C=args.C,
        alpha=args.alpha,
        seed=args.seed,
    )
    try:
        options = options.resolved()
    except ValueError as e:
        args.parser.error(str(e))
    trained = train(args.data, args.out, options)
    print(f"Model {trained.name}")
    for metric, value in trained.metrics["test_results"].items():
        print(f"  test {metric:<9} {value:.3f}")
    print(f"Saved to {trained.folder.as_posix()}")


def _release_notes(args: argparse.Namespace) -> None:
    from tag_train.release import folder_release_notes

    print(folder_release_notes(args.folder))


def _deploy_summary(args: argparse.Namespace) -> None:
    from tag_train.deploy import deploy_summary, deploy_title, read_config, read_deployed_configs

    name = args.folder.name
    if args.title:
        print(deploy_title(name, args.memory_mib, args.memory_limit_mb))
        return
    deployed = read_deployed_configs(args.deployed_dir) if args.deployed_dir else {}
    deployed.pop(name, None)
    print(
        deploy_summary(
            name,
            read_config(args.folder),
            deployed,
            memory_mib=args.memory_mib,
            limit_mb=args.memory_limit_mb,
            run_url=args.run_url,
            release_url=args.release_url,
        )
    )


def _optional_int(value: str) -> int | None:
    """An int, or None for an empty string (a step output that was never set)."""
    return int(value) if value.strip() else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tag-train", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-data", help="build train.csv, test.csv, tags.json and manifest.json")
    prepare.add_argument("--out", type=Path, required=True, help="folder to write the dataset to")
    prepare.add_argument("--size", type=int, default=50_000, help="target number of posts before the tag filter")
    prepare.add_argument("--n-tags", type=int, default=200, help="number of most frequent tags to keep")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--v1", type=Path, default=V1_PATH, help="v1 source CSV (default: %(default)s)")
    prepare.add_argument("--course", type=Path, default=COURSE_PATH, help="course source CSV (default: %(default)s)")
    prepare.set_defaults(run=_prepare_data)

    from tag_train.training import ALGOS

    training = commands.add_parser("train", help="train an ML model on a data-v2 folder and save its model folder")
    training.add_argument("--data", type=Path, required=True, help="folder with train.csv, test.csv, tags.json, manifest.json")
    training.add_argument("--algo", choices=list(ALGOS), required=True)
    training.add_argument("--out", type=Path, required=True, help="folder to write the model folder into")
    training.add_argument("--suffix", help="added to the model name: <algo>-<suffix>-YYYYMMDD-HHMM")
    training.add_argument("--train-size", type=int, default=0, help="posts to sample from train.csv (0: all of them)")
    training.add_argument("--max-features", type=int, default=50_000, help="TF-IDF vocabulary size (default: %(default)s)")
    training.add_argument("--ngram-max", type=int, choices=[1, 2], default=1, help="longest word n-gram (default: %(default)s)")
    regularisation = training.add_mutually_exclusive_group()
    regularisation.add_argument("--C", type=float, help="logreg and linearsvc (default: 10 for logreg, 1 for linearsvc)")
    regularisation.add_argument("--alpha", type=float, help="complementnb smoothing (default: 1)")
    training.add_argument("--seed", type=int, default=42)
    training.set_defaults(run=_train, parser=training)

    notes = commands.add_parser("release-notes", help="print the Markdown notes of a model folder's release")
    notes.add_argument("folder", type=Path, help="model folder with a tagging_config.json")
    notes.set_defaults(run=_release_notes)

    deploy = commands.add_parser("deploy-summary", help="print the description (or title) of a model's deploy PR")
    deploy.add_argument("folder", type=Path, help="the new model folder, with a tagging_config.json")
    deploy.add_argument("--deployed-dir", type=Path, help="folder holding the deployed model folders")
    deploy.add_argument("--memory-mib", type=_optional_int, default=None, help="measured memory; empty: not measured")
    deploy.add_argument("--memory-limit-mb", type=int, default=400, help="(default: %(default)s)")
    deploy.add_argument("--run-url", default="", help="URL of the workflow run")
    deploy.add_argument("--release-url", default="", help="URL of the model release")
    deploy.add_argument("--title", action="store_true", help="print the PR title instead of its description")
    deploy.set_defaults(run=_deploy_summary)

    args = parser.parse_args(argv)
    args.run(args)
