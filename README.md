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
| ML model (TF-IDF + LogReg) | 0.532 | **0.427** | 0.627 | **0.665** | 37 s (CPU) |
| DL model (DistilBERT) | **0.538** | 0.377 | **0.656** | 0.654 | 342 s (GPU) |

**Conclusion.** The two models tie on frequent tags: the micro-F1 and P@1 gaps are within the noise of a 410-post test set.
The ML model is better on rare tags (macro-F1) and readily predicts several tags. DistilBERT rarely goes beyond one tag:
it was still improving at its last epoch, and its uncased tokenizer mangles `C#`/`C++`. At this data size, the ML model is
the better PoC choice: it is 9× cheaper to train, needs no GPU, and is explainable. The full analysis and DL
improvement ideas (longer training, per-tag thresholds, code-aware model, ML+DL ensemble) are in section 9 of the notebook.

## Trained models

The trained models are too large for the repository (DistilBERT weights: 268 MB). They are published as
[`models.zip` in the `models-v1` release](https://github.com/lrondal/poc-nlp/releases/tag/models-v1). Unzip it at the repository root:

| Folder | Content | Reload with |
|---|---|---|
| `models/tfidf_logreg_tag_predictor/` | `model.joblib` (TF-IDF + LogReg pipeline) | `joblib.load(...)` |
| `models/distilbert_tag_predictor/` | best-epoch weights + tokenizer | `AutoModelForSequenceClassification.from_pretrained(...)` |

Each folder has a `tagging_config.json` with the kept tags, the decision threshold and the test results.
The notebook regenerates both folders (and downloads `models.zip` on Colab).

## Data

Stack Overflow content is licensed under [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/) by Stack Exchange, Inc. and its contributors.
