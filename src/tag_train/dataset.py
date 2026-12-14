"""Build the `data-v2` dataset: merge the v1, course and Hugging Face posts into one schema, deduplicate them,
fix the tag list and split them into train and test files.

Every source is first converted to the common schema (`COLUMNS`), one row per (post, tag).
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

DATA_VERSION = "v2"  # recorded in manifest.json, then in the config of every model trained on it
COLUMNS = ["post_id", "tag_name", "tag_id", "tag_position", "title", "source"]
TEST_SHARE = 0.2
COURSE_TAG_COLUMNS = ["tag1", "tag2", "tag3", "tag4", "tag5"]


def _to_schema(posts: pd.DataFrame, source: str) -> pd.DataFrame:
    """Order the columns, set the dtypes and the `source` of rows that already hold the other columns."""
    posts = posts.assign(source=source)
    if "tag_id" not in posts:
        posts["tag_id"] = pd.NA
    return posts[COLUMNS].astype(
        {"post_id": "int64", "tag_name": "string", "tag_id": "Int64", "tag_position": "int64", "title": "string"}
    ).reset_index(drop=True)


def read_course(path: Path) -> pd.DataFrame:
    """Read the course source (`question;tag1..tag5`, UTF-8 with BOM, empty cells for missing tags).

    Its posts have no id: post number i (from 0) gets the id -(i + 1), which no real post id can clash with.
    """
    questions = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    questions["post_id"] = -(questions.index + 1)
    rows = questions.melt(
        id_vars=["post_id", "question"], value_vars=COURSE_TAG_COLUMNS, var_name="column", value_name="tag_name"
    )
    rows["tag_name"] = rows["tag_name"].str.strip()
    rows = rows[rows["tag_name"] != ""]
    rows["column_index"] = rows["column"].map(COURSE_TAG_COLUMNS.index)
    rows = rows.sort_values(["post_id", "column_index"], ascending=[False, True])
    rows["tag_position"] = rows.groupby("post_id").cumcount()
    return _to_schema(rows.rename(columns={"question": "title"}), "course")


def read_v1(path: Path) -> pd.DataFrame:
    """Read the v1 source, which is already in the common schema except for `source`."""
    return _to_schema(pd.read_csv(path), "v1")


def hf_posts(dump: pd.DataFrame) -> pd.DataFrame:
    """Convert rows of the Stack Overflow data dump (`Id`, `PostTypeId`, `Title`, `Tags` as a list) to the schema.

    Only questions (`PostTypeId` 1) with a title and at least one tag are kept.
    """
    questions = dump[(dump["PostTypeId"] == 1) & dump["Title"].notna()]
    rows = questions[["Id", "Title", "Tags"]].explode("Tags").dropna(subset=["Tags"])
    rows = rows.rename(columns={"Id": "post_id", "Title": "title", "Tags": "tag_name"})
    rows["tag_position"] = rows.groupby("post_id").cumcount()
    return _to_schema(rows, "hf")


@dataclass(frozen=True)
class Source:
    """One input of the dataset, already in the common schema. `sampled` sources only fill up to the target size;
    the others are kept in full."""

    name: str
    posts: pd.DataFrame
    origin: str
    revision: str | None
    licence: str
    sampled: bool = False


def normalise_title(titles: pd.Series) -> pd.Series:
    """Lower case, whitespace collapsed: two titles that only differ in these are the same question."""
    return titles.str.lower().str.split().str.join(" ")


def _deduplicate(posts: pd.DataFrame) -> pd.DataFrame:
    """One row per post (`post_id`, `source`, `title`), in priority order, with the reason each one is dropped
    (`duplicate_post_id`, `duplicate_title`) or none if it is kept."""
    posts = posts.drop_duplicates(["source", "post_id"]).reset_index(drop=True)
    posts["dropped"] = pd.Series(pd.NA, index=posts.index, dtype="string")
    posts.loc[posts.duplicated("post_id"), "dropped"] = "duplicate_post_id"
    titles = normalise_title(posts["title"])
    first_kept = titles[posts["dropped"].isna()].drop_duplicates()
    same_title = posts["dropped"].isna() & ~posts.index.isin(first_kept.index)
    posts.loc[same_title, "dropped"] = "duplicate_title"
    return posts


def _sample(posts: pd.DataFrame, sampled_sources: set[str], size: int, seed: int) -> None:
    """Mark as `not_sampled` the posts of sampled sources that are not needed to reach `size` posts in total."""
    kept = posts["dropped"].isna()
    candidates = posts[kept & posts["source"].isin(sampled_sources)].sort_values(["source", "post_id"])
    wanted = max(0, size - int((kept & ~posts["source"].isin(sampled_sources)).sum()))
    chosen = candidates.sample(n=min(wanted, len(candidates)), random_state=seed).index
    posts.loc[candidates.index.difference(chosen), "dropped"] = "not_sampled"


def _select_tags(rows: pd.DataFrame, posts: pd.DataFrame, n_tags: int) -> list[str]:
    """The `n_tags` tags carried by the most kept posts (ties broken by name). Kept posts that carry none of them
    are marked `no_kept_tag`."""
    kept_posts = posts.loc[posts["dropped"].isna(), ["post_id", "source"]]
    kept_rows = rows.merge(kept_posts, on=["post_id", "source"])
    counts = kept_rows.drop_duplicates(["source", "post_id", "tag_name"]).groupby("tag_name").size()
    tags = counts.reset_index(name="posts").sort_values(["posts", "tag_name"], ascending=[False, True])
    tags = tags["tag_name"].head(n_tags).tolist()

    with_tag = kept_rows.loc[kept_rows["tag_name"].isin(tags), ["post_id", "source"]].drop_duplicates()
    has_tag = posts.merge(with_tag, on=["post_id", "source"], how="left", indicator=True)["_merge"].eq("both")
    posts.loc[posts["dropped"].isna() & ~has_tag.to_numpy(), "dropped"] = "no_kept_tag"
    return tags


def _split(posts: pd.DataFrame, test_share: float, seed: int) -> pd.Series:
    """For each kept post, whether it goes to the test file: `test_share` of the posts of each source, at random."""
    rng = np.random.default_rng(seed)
    in_test = pd.Series(False, index=posts.index)
    for _, group in posts.sort_values("post_id").groupby("source", sort=True):
        test_index = rng.permutation(group.index.to_numpy())[: round(test_share * len(group))]
        in_test[test_index] = True
    return in_test


def _tag_ids(rows: pd.DataFrame) -> pd.Series:
    """One id per tag name: the first id a source gives it (in priority order), otherwise a new id above all of them,
    in name order."""
    known = rows.dropna(subset=["tag_id"]).drop_duplicates("tag_name").set_index("tag_name")["tag_id"]
    new_names = sorted(set(rows["tag_name"]) - set(known.index))
    first_new = int(known.max()) + 1 if len(known) else 1
    ids = pd.concat([known, pd.Series(range(first_new, first_new + len(new_names)), index=new_names)])
    return rows["tag_name"].map(ids).astype("Int64")


def _source_summary(source: Source, posts: pd.DataFrame) -> dict:
    mine = posts[posts["source"] == source.name]
    return {
        "origin": source.origin,
        "revision": source.revision,
        "licence": source.licence,
        "posts_read": len(mine),
        "posts_kept": int(mine["dropped"].isna().sum()),
        "posts_dropped": _counts(mine["dropped"]),
    }


def _counts(values: pd.Series) -> dict[str, int]:
    return {value: int(n) for value, n in values.value_counts().sort_index().items()}


def _file_summary(rows: pd.DataFrame) -> dict:
    posts = rows.drop_duplicates(["source", "post_id"])
    return {
        "posts": len(posts),
        "rows": len(rows),
        "posts_per_source": _counts(posts["source"]),
        "rows_per_source": _counts(rows["source"]),
    }


def prepare_data(sources: list[Source], out: Path, *, size: int, n_tags: int, seed: int) -> dict:
    """Merge the sources (given in priority order), write `train.csv`, `test.csv`, `tags.json` and `manifest.json`
    into `out`, and return the manifest."""
    rows = pd.concat([source.posts for source in sources], ignore_index=True)
    rows["tag_id"] = _tag_ids(rows)
    posts = _deduplicate(rows[["post_id", "source", "title"]])
    _sample(posts, {source.name for source in sources if source.sampled}, size, seed)
    tags = _select_tags(rows, posts, n_tags)

    kept = posts[posts["dropped"].isna()][["post_id", "source"]]
    kept["in_test"] = _split(kept, TEST_SHARE, seed)
    rows = rows.merge(kept, on=["post_id", "source"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "tags.json").write_text(json.dumps(tags, indent=2))
    rows[~rows["in_test"]][COLUMNS].to_csv(out / "train.csv", index=False)
    rows[rows["in_test"]][COLUMNS].to_csv(out / "test.csv", index=False)

    files = {"train.csv": rows[~rows["in_test"]], "test.csv": rows[rows["in_test"]]}
    manifest = {
        "data_version": DATA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "target_size": size,
        "n_tags": len(tags),
        "tags": tags,
        "sources": {source.name: _source_summary(source, posts) for source in sources},
        "files": {name: _file_summary(file_rows) for name, file_rows in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
