"""Train an ML model on a `data-v2` dataset folder and save it as a model folder that the API loads.

The training posts are split 90/10 (within each source) into fit and validation posts. The model is fitted on the
first, its decision threshold is tuned on the second, and it is evaluated once on `test.csv`.
"""

import json
import re
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import LinearSVC

from tag_api.decision import predicted_tags_matrix, tag_scores
from tag_train.dataset import DATA_VERSION

VALIDATION_SHARE = 0.1
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.01)
TOKEN_PATTERN = r"(?u)\.?[\w#+]+(?:[.\-][\w#+]+)*"  # keeps tags such as c#, c++, .net and asp.net-mvc whole
# The name is also a release tag and a branch name, where git refuses ".."
SUFFIX_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_-]|\.(?!\.)){0,39}")



@dataclass(frozen=True)
class Algo:
    """A classifier family that `--algo` can pick: one classifier per kept tag, set by one regularisation option."""

    description: str  # the `model` field of tagging_config.json
    regularisation: str  # the TrainOptions field it takes: "C" or "alpha"
    default: float
    classifier: Callable[[float], object]


ALGOS = {
    "logreg": Algo(
        "TF-IDF (word n-grams) + One-vs-Rest LogisticRegression",
        "C",
        10.0,  # the best C of the v1 search
        lambda C: LogisticRegression(C=C, max_iter=2000),
    ),
    "linearsvc": Algo(
        "TF-IDF (word n-grams) + One-vs-Rest LinearSVC (tag score: sigmoid of the decision function)",
        "C",
        1.0,
        lambda C: LinearSVC(C=C),
    ),
    "complementnb": Algo(
        "TF-IDF (word n-grams) + One-vs-Rest ComplementNB", "alpha", 1.0, lambda alpha: ComplementNB(alpha=alpha)
    ),
}


@dataclass(frozen=True)
class TrainOptions:
    """The `tag-train train` options that shape the model; saved as its `hyperparameters`."""

    algo: str
    suffix: str | None = None
    train_size: int = 0  # 0: every training post
    max_features: int = 50_000
    ngram_max: int = 1
    C: float | None = None  # logreg and linearsvc only; None: the algorithm's default
    alpha: float | None = None  # complementnb only; None: the default
    seed: int = 42

    def resolved(self) -> "TrainOptions":
        """The same options with the algorithm's default C or alpha filled in. Fails on an option the algorithm
        does not take."""
        if self.algo not in ALGOS:
            raise ValueError(f"unknown algo '{self.algo}', expected one of {', '.join(ALGOS)}")
        if self.suffix is not None and not SUFFIX_PATTERN.fullmatch(self.suffix):
            raise ValueError(
                f"invalid suffix '{self.suffix}': at most 40 letters, digits, '.', '_' or '-', not starting with '.', "
                "'_' or '-', without '..'"
            )
        algo = ALGOS[self.algo]
        other = "alpha" if algo.regularisation == "C" else "C"
        if getattr(self, other) is not None:
            raise ValueError(f"--{other} does not apply to {self.algo}, use --{algo.regularisation}")
        value = getattr(self, algo.regularisation)
        return replace(self, **{algo.regularisation: algo.default if value is None else value})

    def hyperparameters(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class TrainedModel:
    name: str
    folder: Path
    metrics: dict  # what `metrics.json` holds


@dataclass(frozen=True)
class LabelledPosts:
    titles: list[str]
    labels: np.ndarray  # one row per post, one 0/1 column per kept tag
    sources: list[str]


def model_name(algo: str, suffix: str | None, started_at: datetime) -> str:
    """`<algo>[-<suffix>]-YYYYMMDD-HHMM`, in UTC."""
    stamp = started_at.astimezone(UTC).strftime("%Y%m%d-%H%M")
    return "-".join([algo, *([suffix] if suffix else []), stamp])


def read_posts(path: Path, tags: list[str]) -> LabelledPosts:
    """One entry per post of a data-v2 CSV, labelled with its kept tags. Posts without kept tags are left out."""
    rows = pd.read_csv(path, usecols=["post_id", "tag_name", "title", "source"], dtype={"tag_name": str})
    rows = rows[rows["tag_name"].isin(tags)]
    posts = rows.groupby("post_id", sort=True).agg(title=("title", "first"), source=("source", "first"))
    columns = pd.Categorical(rows["tag_name"], categories=tags).codes
    labels = np.zeros((len(posts), len(tags)), dtype=np.int8)
    labels[posts.index.get_indexer(rows["post_id"]), columns] = 1
    return LabelledPosts(posts["title"].astype(str).tolist(), labels, posts["source"].tolist())


def _subset(posts: LabelledPosts, index: np.ndarray) -> LabelledPosts:
    return LabelledPosts([posts.titles[i] for i in index], posts.labels[index], [posts.sources[i] for i in index])


def make_model(options: TrainOptions) -> Pipeline:
    vectorizer = TfidfVectorizer(
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, options.ngram_max),
        max_features=options.max_features,
        sublinear_tf=True,
    )
    algo = ALGOS[options.algo]
    classifier = algo.classifier(getattr(options, algo.regularisation))
    return make_pipeline(vectorizer, OneVsRestClassifier(classifier))


def tune_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """The global threshold of the grid that maximises micro-F1 of the API's decision rule."""
    f1s = [f1_score(labels, predicted_tags_matrix(scores, t), average="micro", zero_division=0) for t in THRESHOLD_GRID]
    return round(float(THRESHOLD_GRID[int(np.argmax(f1s))]), 2)


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Micro-F1 and macro-F1 of the decision rule, precision of the best tag and recall of the top three."""
    pred = predicted_tags_matrix(scores, threshold)
    top3 = np.argsort(-scores, axis=1)[:, :3]
    hits_at_3 = np.take_along_axis(labels, top3, axis=1).sum(axis=1)
    return {
        "micro_f1": float(f1_score(labels, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "p@1": float(labels[np.arange(len(labels)), scores.argmax(axis=1)].mean()),
        "r@3": float((hits_at_3 / labels.sum(axis=1)).mean()),
        "threshold": threshold,
    }


def train(data_dir: Path, out_dir: Path, options: TrainOptions, now: datetime | None = None) -> TrainedModel:
    """Train a model on the dataset in `data_dir` and save it to `out_dir/<name>/`."""
    started_at = (now or datetime.now(UTC)).astimezone(UTC)
    options = options.resolved()
    tags = json.loads((data_dir / "tags.json").read_text())
    manifest = json.loads((data_dir / "manifest.json").read_text())

    posts = read_posts(data_dir / "train.csv", tags)
    if options.train_size:
        sample = np.random.default_rng(options.seed).permutation(len(posts.titles))[: options.train_size]
        posts = _subset(posts, np.sort(sample))
    fit_index, validation_index = train_test_split(
        np.arange(len(posts.titles)), test_size=VALIDATION_SHARE, random_state=options.seed, stratify=posts.sources
    )
    fit, validation = _subset(posts, fit_index), _subset(posts, validation_index)
    test = read_posts(data_dir / "test.csv", tags)

    with warnings.catch_warnings():
        # scikit-learn 1.6.1 (pinned to load the v1 model) passes an option that recent SciPy no longer knows
        warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
        model = make_model(options).fit(fit.titles, fit.labels)
    threshold = tune_threshold(validation.labels, tag_scores(model, validation.titles))
    test_results = evaluate(test.labels, tag_scores(model, test.titles), threshold)

    name = model_name(options.algo, options.suffix, started_at)
    folder = out_dir / name
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, folder / "model.joblib")
    config = {
        "model": ALGOS[options.algo].description,
        "sklearn_version": sklearn.__version__,
        "kept_tags": tags,
        "threshold": threshold,
        # the published data-v2 manifest predates its data_version field
        "data_version": manifest.get("data_version", DATA_VERSION),
        "trained_at": started_at.isoformat(timespec="seconds"),
        "algo": options.algo,
        "hyperparameters": options.hyperparameters(),
        "test_results": test_results,
    }
    (folder / "tagging_config.json").write_text(json.dumps(config, indent=2))
    metrics = {
        "name": name,
        "folder": folder.as_posix(),
        "algo": options.algo,
        "data_version": config["data_version"],
        "trained_at": config["trained_at"],
        "hyperparameters": config["hyperparameters"],
        "posts": {"fit": len(fit.titles), "validation": len(validation.titles), "test": len(test.titles)},
        "test_results": test_results,
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return TrainedModel(name, folder, metrics)
