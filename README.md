# Stack Overflow tag prediction from titles: ML vs DL PoC

Proof of concept: given only the **title** of a Stack Overflow post, predict its **tags**, and compare two approaches on the same data and metrics.

| | Approach |
|---|---|
| **ML model** | TF-IDF (word + character n-grams) → One-vs-Rest logistic regression (scikit-learn) |
| **DL model** | Fine-tuned `distilbert-base-uncased` with a multi-label sigmoid head (Hugging Face `transformers`, PyTorch) |

Domain vocabulary (post, title, tag, kept tag, label set, …) is defined in [`GLOSSARY.md`](GLOSSARY.md).

## Run it

### Option A: locally with uv

[uv](https://docs.astral.sh/uv/) installs the right Python version (3.12) and all dependencies, pinned in `uv.lock`.

**1. Install uv** (once per machine)

- Windows (PowerShell):
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- macOS / Linux:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Alternatives: `pipx install uv`, `brew install uv` or `winget install --id=astral-sh.uv -e`.
Open a new terminal, then check the installation with `uv --version`.

**2. Get the code and install the dependencies**

```bash
git clone https://github.com/lrondal/poc-nlp.git
cd poc-nlp
uv sync
```

`uv sync` downloads Python 3.12 if needed, creates a `.venv/` folder and installs the exact versions from `uv.lock`
(including JupyterLab, from the `dev` group).

**3. Run the notebook**

```bash
uv run jupyter lab notebooks/stackoverflow_tag_prediction.ipynb
```

Then *Run → Run All Cells*. To run it headless instead and save the outputs into the notebook:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/stackoverflow_tag_prediction.ipynb
```

**GPU (optional).** On Windows, `uv sync` installs the CPU build of PyTorch: the ML part runs fine (~30 s), but
fine-tuning DistilBERT on CPU takes a long time. With an NVIDIA GPU, replace it with a CUDA build
(pick the `cuXXX` matching your driver on [pytorch.org](https://pytorch.org/get-started/locally/)):

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --reinstall
uv run python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

Use `uv run --no-sync jupyter lab ...` afterwards, otherwise `uv run` resyncs the lockfile and puts the CPU build back.

### Option B: Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lrondal/poc-nlp/blob/main/notebooks/stackoverflow_tag_prediction.ipynb)

1. Open [`notebooks/stackoverflow_tag_prediction.ipynb`](notebooks/stackoverflow_tag_prediction.ipynb) in Google Colab (badge above).
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. The first cell clones this repository to get the data; everything else is preinstalled on Colab.

The ML part also runs on any laptop CPU in about 30 seconds; the DL part needs a GPU to be practical.

## Method

1. **Data**: `data/stackoverflow_posts.csv`, one row per *(post, tag)*: 4,609 posts, 682 distinct tags, 1–5 tags per post.
2. **Kept tags**: only tags present on ≥ 20 posts are predicted (86 tags); posts left without any kept tag are dropped (4,100 posts remain).
3. **Split**: by post, 80 / 10 / 10 train / validation / test, fixed seed, identical for both models.
4. **Decision rule**: each model scores every kept tag in [0, 1]; predicted tags are those above a threshold tuned on validation (max micro-F1), with at least the top tag.
5. **Metrics on test**: micro-F1 (headline), macro-F1, precision@1, recall@3, training time.

## Results

Test set (410 posts), Colab run with a T4 GPU:

| Model | micro-F1 | macro-F1 | P@1 | R@3 | Training time |
|---|---|---|---|---|---|
| ML model (TF-IDF + LogReg) | 0.532 | 0.427 | 0.627 | 0.665 | 58 s (CPU, incl. `C` search) |
| DL model (DistilBERT) | **0.551** | **0.495** | **0.649** | **0.671** | 523 s (GPU, best epoch 27, early stop at 32) |

**Conclusion.** Trained for up to 40 epochs with early stopping, DistilBERT now beats the ML model on all four metrics.
The micro-F1 gain (+0.020) is of the order of the noise of a 410-post test set, but the macro-F1 gain (+0.068) shows it is
clearly better on rare tags, and it now predicts several tags per post. The ML model stays better on symbol-heavy tags
(`c++`, `css`), which the uncased tokenizer mangles, and is 9× cheaper to train, needs no GPU, is 16× smaller and is
explainable. Verdict: the DL model if prediction quality is the priority; the ML model as a cheap, explainable baseline.
The full analysis and next DL ideas (per-tag thresholds, code-aware model, ML+DL ensemble) are in section 9 of the notebook.

## Trained models

The trained models are too large for the repository. Each model is published on **its own GitHub release**, tagged
`model-<name>`, whose single asset `<name>.zip` holds the model folder `<name>/`; the release notes give its test metrics,
data version and hyperparameters. Each folder has a `tagging_config.json` with the kept tags, the decision threshold,
the test results and, when known, `data_version`, `trained_at` (ISO 8601, UTC) and `algo`.

[`deployed_models.txt`](deployed_models.txt) lists the models served by the Docker image, hence on Render: one model
name per line, `#` comments allowed. To download them into `models/` locally:

```bash
python scripts/download_models.py            # = python scripts/download_models.py deployed_models.txt models
```

| Release | Folder | Content |
|---|---|---|
| [`model-tfidf_logreg-v1`](https://github.com/lrondal/poc-nlp/releases/tag/model-tfidf_logreg-v1) | `models/tfidf_logreg-v1/` | the v1 ML model (TF-IDF + LogReg, `model.joblib`), data `v1` |
| [`v1.0.0`](https://github.com/lrondal/poc-nlp/releases/tag/v1.0.0) (`models.zip`) | `models/tfidf_logreg_tag_predictor/`, `models/distilbert_tag_predictor/` | both v1 models as the notebook saved them; the DL model needs about 1 GB of RAM and is not deployed |

The notebook regenerates the two v1 folders (and downloads `models.zip` on Colab).

**Publishing a model.** `scripts/publish_model.sh <models_dir> <name>` zips `<models_dir>/<name>/` and creates the
release `model-<name>` with notes generated by `uv run tag-train release-notes <folder>` (needs an authenticated `gh`).
Releases are never overwritten nor deleted.

## Prediction API

A [FastAPI](https://fastapi.tiangolo.com/) app (`src/tag_api/`) serves **every model found in `models/`**: the ML model
and the DL model, and any later version dropped next to them. You choose the model that predicts with the `model` query
parameter. It only needs the trained model folders, not the training data. With the dependencies installed (`uv sync`)
and the models downloaded into `models/` (see above):

```bash
uv run uvicorn tag_api.main:app
```

Interactive docs: <http://localhost:8000/docs>.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | – | status, loaded model names, default model, batch limit |
| `GET /models` | – | `{"default", "models": [{"name", "description", "threshold", "kept_tags", "test_results", "data_version", "trained_at", "algo", "is_default"}, ...]}`, default first; the last three are `null` when the model's `tagging_config.json` lacks them |
| `POST /predict` | JSON `{"title": "...", "threshold": 0.3}` (`threshold` optional) | `{"model", "title", "threshold", "tags": [{"tag", "score"}, ...]}` |
| `POST /predict/batch` | JSON `{"titles": ["...", {"title": "...", "threshold": 0.3}, ...]}` | `{"model", "predictions": [{"title", "threshold", "tags"}, ...]}`, same order as the titles |
| `POST /predict/batch/file` | UTF-8 CSV file with a `title` column and an optional `threshold` column (other columns ignored) | same as `/predict/batch`, same order as the rows |

**Choosing the model.** The three `POST` endpoints accept an optional `?model=<name>`, where the name is the model's folder
name (`tfidf_logreg-v1`, `distilbert_tag_predictor`, ...; `GET /models` lists them). Without it, the
**default model** answers: the loaded model with the highest test micro-F1 (models without test results rank last,
ties are broken by name). The v1 and v2 models are tested on different test sets, so the data version is shown next to
each score. An unknown name is rejected with a 422 listing the available models. Every response says which
model produced the predicted tags.

**Choosing the decision threshold.** By default, each model applies its own decision threshold, tuned on validation
(`GET /models` shows it). The three `POST` endpoints accept an optional `?threshold=<0..1>` that replaces it for the
whole request, and each title can carry its own: the `threshold` field of the JSON title (a batch mixes plain strings and
`{"title", "threshold"}` objects), or the `threshold` column of the CSV (an empty cell falls back to the request's or the
model's threshold). Priority: the title's own threshold, then `?threshold=`, then the model's. Every prediction says which
threshold was applied. A threshold outside [0, 1] (or not a number in the CSV, with its line numbers) is rejected with a 422.

**Model discovery.** At startup, each subfolder of `MODELS_DIR` is loaded if it has a `tagging_config.json` and its files
are recognised: `model.joblib` for an ML model (scikit-learn), `config.json` plus weights for a DL model (Hugging Face).
Other folders are skipped with a warning in the logs. The app refuses to start if no model at all can be loaded.
Adding a model version only means adding its folder and restarting.

Both models follow the notebook's decision rule: tags whose tag score reaches the decision threshold, at most 5,
always at least the best one. Empty titles, a CSV without a `title` column or too many titles are rejected with a 422.

Ready-made inputs are in [`examples/`](examples/); `single.json` sets a threshold, `batch.json` and `titles.csv` give
one to some titles only, so the others use the request's or the model's threshold:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/single.json
curl -X POST "localhost:8000/predict?model=tfidf_logreg-v1" -H "Content-Type: application/json" -d @examples/single.json
curl -X POST "localhost:8000/predict/batch?model=distilbert_tag_predictor" -H "Content-Type: application/json" -d @examples/batch.json
curl -X POST "localhost:8000/predict/batch/file?model=tfidf_logreg-v1&threshold=0.4" -F "file=@examples/titles.csv"
curl localhost:8000/models
```

Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `MAX_BATCH_SIZE` | `50` | max titles per batch request (JSON or CSV) |
| `MODELS_DIR` | `models` | folder holding one subfolder per model |

The ML model is loaded with scikit-learn 1.6.1, the version it was trained with, so its tag scores match the notebook.

Tests (`uv run pytest`) use fake models, plus one test per real model that is skipped when its folder under `models/` is absent.

## Web interface

A [Streamlit](https://streamlit.io/) app (`src/tag_ui/`) to test the models without curl. It is a client of the API:
it loads no model itself, so the decision rule, the batch limit and the CSV checks are the API's. Start the API, then
the interface in a second terminal:

```bash
uv run uvicorn tag_api.main:app
uv run streamlit run src/tag_ui/app.py
```

The sidebar lists the models the API has loaded, each labelled with what is known of its test micro-F1, data version,
training date and algorithm (for example `tfidf_logreg-v1 (micro-F1 0.532 · data v1 · 2026-12-08 · logreg)`), with the
default (best) model preselected. It shows the selected model's description, threshold, number of kept tags, data
version, training date, algorithm and test metrics. "Refresh
models" fetches the list again, for example after adding a model to the API. Three tabs:

- **Single title**: a decision threshold slider, starting at the selected model's own threshold (and reset to it when
  another model is selected); the predicted tags as badges, each with its tag score as a bar.
- **Several titles**: one title per line (blank lines are ignored), optionally ending with `| 0.3` to give that title its
  own decision threshold (`|` followed by something else stays in the title); the results come as a table with the
  threshold applied to each title, in input order, downloadable as CSV.
- **CSV file**: a UTF-8 CSV with a `title` column and an optional `threshold` column, previewed and then sent as is to
  `/predict/batch/file`; same table and download.

Every request names the selected model, and the results say which model produced them. API errors (empty title, too many
titles, CSV without a `title` column...) are shown with the API's explanation.

**Look.** The interface has a blocky, pixel-art theme: grass and dirt background, stone buttons, tabs as hotbar slots,
predicted tags as grass blocks and tag scores as experience bars. It is plain CSS in `src/tag_ui/theme.py` (pixel fonts
from Google Fonts, monospace when offline) plus the accent colours in `.streamlit/config.toml`, which Streamlit reads
when started from the repository root.

| Variable | Default | Meaning |
|---|---|---|
| `API_URL` | `http://localhost:8000` | address of the prediction API |

## Docker and deployment on Render

The [`Dockerfile`](Dockerfile) builds one image for both services. While building, it downloads the models listed in
[`deployed_models.txt`](deployed_models.txt) from their releases (no need to have `models/` locally; the build fails if
one cannot be downloaded), installs the dependencies pinned in `uv.lock` (CPU build of PyTorch on Linux) and listens on
`$PORT` (default `8000`). The `SERVICE` variable picks what it runs: `api` (default) or `ui`.

```bash
docker build -t poc-nlp .
docker network create poc-nlp
docker run --rm --name api --network poc-nlp -p 8000:8000 poc-nlp
docker run --rm --network poc-nlp -p 8501:8501 -e SERVICE=ui -e PORT=8501 -e API_URL=http://api:8000 poc-nlp
```

[`render.yaml`](render.yaml) is a Render Blueprint declaring the two web services on the Free plan (512 MB of RAM):
`poc-nlp-api`, which serves the models of `deployed_models.txt`, and `poc-nlp-ui`. Free services sleep after 15 minutes
without traffic: the first request after that takes about a minute. On Render: *New → Blueprint*, pick this repository,
give `API_URL` the API's public address (`https://poc-nlp-api.onrender.com`, shown on the API service's page), then
*Apply*. Every push to `main` redeploys both services.

**Adding a model to the deployment.** The [`train` workflow](#train-a-new-model) does steps 1 to 3 for a model
it trains. By hand:

1. Publish its folder as release `model-<name>` (`scripts/publish_model.sh models <name>`).
2. Add `<name>` on its own line in `deployed_models.txt` (remove a line to undeploy a model) and open a pull request.
3. The `memory` workflow builds the image, starts the API, predicts once with each model and fails if the API's
   resident memory is above 400 MB. Run the same check locally with `scripts/check_memory.sh [extra_models_dir]`
   (`extra_models_dir`: model folders added on top of the deployed ones; `MEMORY_LIMIT_MB` changes the limit).
4. Merging the pull request into `main` redeploys Render.

**Continuous integration.** [`tests.yml`](.github/workflows/tests.yml) runs `uv run pytest` on every pull request and
push to `main`; [`memory.yml`](.github/workflows/memory.yml) runs the memory check on pull requests that change
`deployed_models.txt`, the `Dockerfile` or the scripts they use.

## Data

Stack Overflow content is licensed under [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/) by Stack Exchange, Inc. and its contributors.

## Dataset v2

A bigger dataset for the next models, published once as the
[`data-v2` release](https://github.com/lrondal/poc-nlp/releases/tag/data-v2) rather than committed. It merges three
sources, in this priority order:

| Source | Origin | Content |
|---|---|---|
| `v1` | [`data/stackoverflow_posts.csv`](data/stackoverflow_posts.csv) | 4,609 posts from around 2009 (the v1 dataset above) |
| `course` | [`data/stackoverflow_questions.csv`](data/stackoverflow_questions.csv), provided by the course (on Moodle) | 4,000 questions from 2024-2025, 2 to 5 tags each, no post id |
| `hf` | Hugging Face dataset [`mikex86/stackoverflow-posts`](https://huggingface.co/datasets/mikex86/stackoverflow-posts), shard `stackoverflow-posts-00057-of-00058.parquet`, revision `9e791fe8997879cf127e2a0b006bad3484bbda32` | 493,597 questions from September 2022 to January 2023, taken from the Stack Exchange data dump; licence CC BY-SA 4.0 (given for each post in `ContentLicense`) |

Rebuild it with:

```bash
uv run tag-train prepare-data --out data-v2 [--size 50000] [--n-tags 200] [--seed 42]
```

The command downloads the Hugging Face shard (about 700 MB, cached by `huggingface_hub`), then:

1. converts every source to the v1 schema plus a `source` column (`post_id, tag_name, tag_id, tag_position, title, source`),
   one row per (post, tag). Course questions get the ids `-1` to `-4000`, which no real post id can clash with. A tag
   keeps its v1 `tag_id`; other tags get new ids above the v1 ones;
2. removes duplicate posts, by `post_id` and by title (lower case, whitespace collapsed), keeping the copy from the
   higher-priority source;
3. keeps every `v1` and `course` post and samples `hf` posts, with the seed, to reach `--size` posts;
4. keeps the `--n-tags` tags carried by the most posts in `tags.json`, and drops the posts that carry none of them.
   Their other tags stay in the files;
5. splits the posts 80/20 into `train.csv` and `test.csv`, by post and within each source, so both files have the same
   mix of old and recent questions;
6. writes `manifest.json`: each source's origin, revision, licence, posts read, kept and dropped (with the reason), the
   seed, the tag list and the posts and rows per file and per source.

With the defaults, 43,519 posts remain (3,962 `v1`, 3,524 `course`, 36,033 `hf`): 34,815 in `train.csv` and 8,704 in
`test.csv`. `--size` counts posts before the tag filter, which drops about 12% of them, mostly rare tags. The same seed
gives the same files; only the date in `manifest.json` changes. The Hugging Face client and `pyarrow` are in the `dev`
dependency group, so the Docker image does not install them.

## Training an ML model on data-v2

`tag-train train` trains a scikit-learn model on CPU and writes a model folder that the API loads as is:

```bash
gh release download data-v2 -D data-v2
uv run tag-train train --data data-v2 --algo logreg|linearsvc|complementnb --out models \
  [--suffix S] [--train-size N] [--max-features 50000] [--ngram-max 1|2] [--C x | --alpha x] [--seed 42]
```

- Every algorithm is TF-IDF on word n-grams (up to `--ngram-max`, at most `--max-features` of them, 50,000 by default
  to keep the model small) followed by one classifier per kept tag: `logreg` (LogisticRegression, `--C`, default 10),
  `linearsvc` (LinearSVC, `--C`, default 1; its tag score is the sigmoid of the decision function) or `complementnb`
  (ComplementNB, `--alpha`, default 1).
- The kept tags are those of `tags.json`, in that order.
- 10% of the training posts, drawn within each source, are held out as validation: the decision threshold that
  maximises micro-F1 on them, with the API's decision rule (at most five predicted tags), becomes the model's default
  threshold. The model is then evaluated once on `test.csv`. `--train-size N` samples N posts of `train.csv` with the
  seed (0, the default, keeps them all) before this split.
- The model is saved to `models/<algo>[-<suffix>]-YYYYMMDD-HHMM/` (UTC start time), with `model.joblib`,
  `tagging_config.json` (kept tags, threshold, `data_version`, `trained_at`, `algo`, `hyperparameters`, `test_results`)
  and `metrics.json` (name, folder, hyperparameters, post counts and test metrics). The command also prints the name,
  the test metrics and the folder.

On the full `data-v2`, on an 8-core laptop CPU:

| `--algo` (defaults) | Training time | Test micro-F1 | Macro-F1 | P@1 | R@3 | Threshold | Folder size |
|---|---|---|---|---|---|---|---|
| `logreg` | 56 s | 0.525 | 0.458 | 0.627 | 0.619 | 0.26 | 37 MB |
| `linearsvc` | 45 s | 0.539 | 0.478 | 0.641 | 0.622 | 0.44 | 37 MB |
| `complementnb` | 24 s | 0.350 | 0.198 | 0.471 | 0.507 | 0.26 | 177 MB |
| `logreg --ngram-max 2` | 84 s | 0.518 | 0.450 | 0.621 | 0.612 | 0.24 | 79 MB |

Word bigrams do not help on these short titles and double the model's size, hence `--ngram-max 1` by default.
`complementnb` keeps several arrays per tag and vocabulary word, so its folder is much bigger for a lower score.
These scores come from the v2 test set and are not directly comparable with the v1 results above.

## Train a new model

The [`train`](.github/workflows/train.yml) workflow trains a model on GitHub's CPU runners, publishes it and proposes
to deploy it, without any local setup. Start it from the **Actions** tab: *train → Run workflow*, fill in the inputs,
then *Run workflow* (or `gh workflow run train.yml -f algo=linearsvc -f suffix=c05 -f C=0.5`). Start it from `main`:
the deploy PR always targets `main`. It opens that PR with the workflow's own `GITHUB_TOKEN`, which needs *Settings →
Actions → General → Allow GitHub Actions to create and approve pull requests* to be ticked once in the repository.

| Input | Default | What it does |
|---|---|---|
| `algo` | `logreg` | classifier after TF-IDF: `logreg`, `linearsvc` or `complementnb` (see above) |
| `suffix` | empty | added to the model name, `<algo>-<suffix>-YYYYMMDD-HHMM`; at most 40 letters, digits, `.`, `_` or `-`, no `..` |
| `train_size` | `0` | training posts sampled from `train.csv`; `0` keeps them all |
| `max_features` | `50000` | TF-IDF vocabulary size |
| `ngram_max` | `1` | longest word n-gram, `1` or `2` |
| `C` | empty | regularisation of `logreg` (default 10) and `linearsvc` (default 1); ignored by `complementnb` |
| `alpha` | empty | smoothing of `complementnb` (default 1); ignored by the others |
| `memory_limit_mb` | `400` | highest API resident memory accepted, in whole MiB (Render Free gives 512 MB) |

The job (a few minutes with the defaults):

1. downloads the `data-v2` release and runs `uv run tag-train train` with the inputs;
2. publishes the model as release `model-<name>` with `<name>.zip` (`scripts/publish_model.sh`); the notes give its
   test metrics, data version and every input. There is **no quality gate**: the model is published whatever its score;
3. builds the image with the deployed models plus the new one and measures the API's memory
   (`scripts/check_memory.sh`), so that the PR already gives the measurement;
4. pushes branch `deploy/<name>`, which adds `<name>` to `deployed_models.txt`, and opens a PR. Its description and
   the job's summary compare the new model's test metrics with the deployed models', give the memory measurement
   against the limit and link the run and the release.

If the memory is above the limit, the release is still published and the PR still opened, but its title starts with
`[OVER MEMORY LIMIT]` (`[MEMORY CHECK FAILED]` when nothing could be measured) and the job fails: do not merge it as
is, for example undeploy another model in the same PR first.

**Checks on the deploy PR.** The PR is opened by `github-actions[bot]`, so GitHub waits for a maintainer's approval
before running `tests.yml` and `memory.yml` on it: click *Approve and run workflows* on the PR page. Do it before
merging when another model was deployed after the training run, since the run's memory measurement did not include
it. Runs left waiting are marked as failed when the PR is merged or closed; they hold no log and can be deleted
(`gh run delete <id>`).

**Deploying or undeploying.** Merging the PR into `main` redeploys Render: the API lists the new model and the web
interface shows it with its data version and metrics. Closing the PR leaves the model on its release only. To undeploy
a model later, delete its line from `deployed_models.txt` in a PR; its release stays, so it can be listed again.
