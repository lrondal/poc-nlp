import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from tag_train.dataset import Source, hf_posts, prepare_data, read_course, read_v1

SCHEMA = ["post_id", "tag_name", "tag_id", "tag_position", "title", "source"]


def write_course(path: Path, lines: list[str]) -> Path:
    """Write a file in the course format: UTF-8 with BOM, CRLF, `;`-separated."""
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8-sig"))
    return path


def test_read_course_converts_each_question_to_one_row_per_tag(tmp_path):
    path = write_course(
        tmp_path / "course.csv",
        [
            "question;tag1;tag2;tag3;tag4;tag5",
            '"Split on ; in ""pandas"" strings";python; pandas ;;;',
            "How to center a div;css;html;flexbox;layout;centering",
        ],
    )
    posts = read_course(path)

    assert list(posts.columns) == SCHEMA
    assert posts[["post_id", "tag_name", "tag_position", "title"]].to_dict("records") == [
        {"post_id": -1, "tag_name": "python", "tag_position": 0, "title": 'Split on ; in "pandas" strings'},
        {"post_id": -1, "tag_name": "pandas", "tag_position": 1, "title": 'Split on ; in "pandas" strings'},
        {"post_id": -2, "tag_name": "css", "tag_position": 0, "title": "How to center a div"},
        {"post_id": -2, "tag_name": "html", "tag_position": 1, "title": "How to center a div"},
        {"post_id": -2, "tag_name": "flexbox", "tag_position": 2, "title": "How to center a div"},
        {"post_id": -2, "tag_name": "layout", "tag_position": 3, "title": "How to center a div"},
        {"post_id": -2, "tag_name": "centering", "tag_position": 4, "title": "How to center a div"},
    ]
    assert (posts["source"] == "course").all()
    assert posts["tag_id"].isna().all()


def test_read_v1_keeps_ids_and_tag_ids_and_marks_the_source(tmp_path):
    path = tmp_path / "v1.csv"
    path.write_text(
        "post_id,tag_name,tag_id,tag_position,title\n"
        "10,php,5,0,Parse a date in PHP\n"
        "10,datetime,7,1,Parse a date in PHP\n"
    )
    posts = read_v1(path)

    assert list(posts.columns) == SCHEMA
    assert posts.to_dict("records") == [
        {"post_id": 10, "tag_name": "php", "tag_id": 5, "tag_position": 0, "title": "Parse a date in PHP", "source": "v1"},
        {"post_id": 10, "tag_name": "datetime", "tag_id": 7, "tag_position": 1, "title": "Parse a date in PHP", "source": "v1"},
    ]


def test_hf_posts_keeps_questions_with_tags_one_row_per_tag():
    dump = pd.DataFrame(
        {
            "Id": [70, 71, 72, 73],
            "PostTypeId": [1, 2, 1, 1],
            "Title": ["Sort a list in Python", None, "Untagged question", "Rust borrow checker error"],
            "Tags": [["python", "sorting"], None, [], ["rust"]],
        }
    )
    posts = hf_posts(dump)

    assert list(posts.columns) == SCHEMA
    assert posts[["post_id", "tag_name", "tag_position", "title", "source"]].to_dict("records") == [
        {"post_id": 70, "tag_name": "python", "tag_position": 0, "title": "Sort a list in Python", "source": "hf"},
        {"post_id": 70, "tag_name": "sorting", "tag_position": 1, "title": "Sort a list in Python", "source": "hf"},
        {"post_id": 73, "tag_name": "rust", "tag_position": 0, "title": "Rust borrow checker error", "source": "hf"},
    ]


def make_posts(source: str, posts: list[tuple[int, str, list[str]]]) -> pd.DataFrame:
    """Rows in the common schema for (post_id, title, tags) triples, without tag ids."""
    return pd.DataFrame(
        [
            {"post_id": post_id, "tag_name": tag, "tag_id": pd.NA, "tag_position": i, "title": title, "source": source}
            for post_id, title, tags in posts
            for i, tag in enumerate(tags)
        ],
        columns=SCHEMA,
    )


def make_source(name: str, posts: list[tuple[int, str, list[str]]], sampled: bool = False) -> Source:
    return Source(name, make_posts(name, posts), origin=f"{name}.csv", revision=None, licence="CC BY-SA", sampled=sampled)


def read_split(out: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(out / "train.csv"), pd.read_csv(out / "test.csv")])


def test_prepare_data_removes_duplicates_keeping_the_higher_priority_source(tmp_path):
    sources = [
        make_source("v1", [(1, "Parse JSON in Python", ["python", "json"]), (2, "Read a file in Python", ["python"])]),
        make_source("course", [(-1, "parse  json in PYTHON ", ["python"]), (-2, "Install pandas", ["python"])]),
        make_source(
            "hf",
            [(2, "Some other title", ["python"]), (3, "install Pandas", ["python"]), (4, "Python decorators", ["python"])],
            sampled=True,
        ),
    ]
    manifest = prepare_data(sources, tmp_path, size=100, n_tags=10, seed=0)

    kept = read_split(tmp_path).drop_duplicates("post_id")
    assert sorted(zip(kept["post_id"], kept["source"])) == [(-2, "course"), (1, "v1"), (2, "v1"), (4, "hf")]
    assert manifest["sources"]["course"]["posts_dropped"]["duplicate_title"] == 1
    assert manifest["sources"]["hf"]["posts_dropped"]["duplicate_post_id"] == 1
    assert manifest["sources"]["hf"]["posts_dropped"]["duplicate_title"] == 1


def test_prepare_data_keeps_full_sources_and_samples_the_rest_up_to_the_size(tmp_path):
    sources = [
        make_source("v1", [(i, f"v1 question {i}", ["python"]) for i in range(1, 4)]),
        make_source("course", [(-i, f"course question {i}", ["python"]) for i in range(1, 3)]),
        make_source("hf", [(100 + i, f"hf question {i}", ["python"]) for i in range(20)], sampled=True),
    ]
    manifest = prepare_data(sources, tmp_path, size=10, n_tags=10, seed=0)

    kept = read_split(tmp_path).drop_duplicates("post_id")
    assert kept["source"].value_counts().to_dict() == {"hf": 5, "v1": 3, "course": 2}
    assert manifest["sources"]["hf"]["posts_dropped"] == {"not_sampled": 15}


def test_prepare_data_keeps_the_most_frequent_tags_and_drops_posts_without_any(tmp_path):
    sources = [
        make_source(
            "v1",
            [
                (1, "q1", ["python", "pandas"]),
                (2, "q2", ["python"]),
                (3, "q3", ["java", "python"]),
                (4, "q4", ["java"]),
                (5, "q5", ["cobol", "pandas"]),
            ],
        ),
        make_source("course", [(-1, "q6", ["flutter"]), (-2, "q7", ["dart", "python"])]),
    ]
    manifest = prepare_data(sources, tmp_path, size=100, n_tags=3, seed=0)

    assert json.loads((tmp_path / "tags.json").read_text()) == ["python", "java", "pandas"]
    kept = read_split(tmp_path)
    assert sorted(kept["post_id"].unique()) == [-2, 1, 2, 3, 4, 5]
    assert manifest["sources"]["course"]["posts_dropped"] == {"no_kept_tag": 1}
    assert manifest["n_tags"] == 3


def split_sources() -> list[Source]:
    return [
        make_source("v1", [(i, f"v1 question {i}", ["python", "json"]) for i in range(1, 11)]),
        make_source("course", [(-i, f"course question {i}", ["flutter"]) for i in range(1, 6)]),
        make_source("hf", [(100 + i, f"hf question {i}", ["python"]) for i in range(20)], sampled=True),
    ]


def test_prepare_data_splits_posts_80_20_within_each_source(tmp_path):
    prepare_data(split_sources(), tmp_path, size=1000, n_tags=10, seed=7)
    train, test = pd.read_csv(tmp_path / "train.csv"), pd.read_csv(tmp_path / "test.csv")

    assert list(train.columns) == SCHEMA
    assert set(train["post_id"]).isdisjoint(test["post_id"])
    assert test.drop_duplicates("post_id")["source"].value_counts().to_dict() == {"hf": 4, "v1": 2, "course": 1}
    assert train.drop_duplicates("post_id")["source"].value_counts().to_dict() == {"hf": 16, "v1": 8, "course": 4}
    assert len(train) + len(test) == 10 * 2 + 5 + 20


def test_prepare_data_gives_identical_files_for_the_same_seed(tmp_path):
    prepare_data(split_sources(), tmp_path / "a", size=20, n_tags=2, seed=7)
    prepare_data(split_sources(), tmp_path / "b", size=20, n_tags=2, seed=7)

    for name in ["train.csv", "test.csv", "tags.json"]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_prepare_data_gives_each_tag_name_one_tag_id_keeping_the_v1_ones(tmp_path):
    v1 = make_posts("v1", [(1, "q1", ["python"]), (2, "q2", ["java"])]).assign(tag_id=[16, 17])
    sources = [
        Source("v1", v1, origin="v1.csv", revision=None, licence="CC BY-SA"),
        make_source("course", [(-1, "q3", ["python", "flutter"])]),
        make_source("hf", [(3, "q4", ["flutter", "rust"])], sampled=True),
    ]
    prepare_data(sources, tmp_path, size=100, n_tags=10, seed=0)

    ids = read_split(tmp_path).groupby("tag_name")["tag_id"].unique().to_dict()
    assert {tag: list(tag_ids) for tag, tag_ids in ids.items() if tag in ("python", "java")} == {
        "python": [16],
        "java": [17],
    }
    assert len(ids["flutter"]) == 1 and len(ids["rust"]) == 1
    assert len({ids[tag][0] for tag in ids}) == 4


def test_prepare_data_writes_a_manifest_with_the_counts_per_source_and_file(tmp_path):
    returned = prepare_data(split_sources(), tmp_path, size=20, n_tags=1, seed=7)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    assert manifest == returned
    assert manifest["data_version"] == "v2"
    assert manifest["seed"] == 7
    assert manifest["tags"] == ["python"]
    assert manifest["sources"]["v1"] == {
        "origin": "v1.csv",
        "revision": None,
        "licence": "CC BY-SA",
        "posts_read": 10,
        "posts_kept": 10,
        "posts_dropped": {},
    }
    assert manifest["sources"]["course"]["posts_dropped"] == {"no_kept_tag": 5}
    assert manifest["sources"]["hf"]["posts_read"] == 20
    assert manifest["sources"]["hf"]["posts_kept"] == 5
    assert manifest["sources"]["hf"]["posts_dropped"] == {"not_sampled": 15}
    assert manifest["files"]["train.csv"] == {
        "posts": 12,
        "rows": 20,
        "posts_per_source": {"hf": 4, "v1": 8},
        "rows_per_source": {"hf": 4, "v1": 16},
    }
    assert manifest["files"]["test.csv"] == {
        "posts": 3,
        "rows": 5,
        "posts_per_source": {"hf": 1, "v1": 2},
        "rows_per_source": {"hf": 1, "v1": 4},
    }
    assert datetime.fromisoformat(manifest["created_at"]).utcoffset() == timedelta(0)
