"""`tag-train` command line: `tag-train prepare-data` builds the `data-v2` dataset."""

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

    args = parser.parse_args(argv)
    args.run(args)
