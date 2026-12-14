# Stack Overflow Tag Prediction

Proof of concept that suggests Stack Overflow tags for a question using only its title, comparing a classic machine-learning approach with a deep-learning approach.

## Data

**Post**:
A single Stack Overflow question, identified by its post id, with one title and one to five tags.
_Avoid_: Question, row, sample

**Title**:
The one-line text of a post; the only input the models see.
_Avoid_: Question, text, body

**Tag**:
A topic keyword attached to a post by its author (e.g. `c#`, `jquery`).
_Avoid_: Label (when talking about the raw data), category, class

**Tag position**:
The order in which a tag appears on a post. Carries no meaning of "main" or "primary" tag in this project.
_Avoid_: Primary tag, main tag

**Source**:
Where a post of the v2 dataset comes from: `v1` (the original CSV), `course` (the course's CSV) or `hf` (the Hugging
Face dump). When a post appears in several sources, the first in this order wins.
_Avoid_: Dataset (for one source)

## Prediction

**Kept tag**:
A tag that a model predicts. In v1: a tag on at least 20 posts. In v2: one of the most frequent tags listed in
`tags.json`. Other tags are ignored.
_Avoid_: Class, target

**Label set**:
The kept tags of a post: what a model must predict for that post. A post whose label set is empty is excluded.
_Avoid_: Ground truth, target tags

**Tag score**:
A model's confidence, between 0 and 1, that a given kept tag belongs to a title.
_Avoid_: Probability, logit

**Decision threshold**:
The tag score a kept tag must reach to be predicted. Each model has its own, tuned on validation; a request or a single
title can replace it.
_Avoid_: Cut-off, confidence threshold

**Predicted tags**:
The kept tags whose tag score reaches the decision threshold (at most five), always containing at least the best-scored tag.
_Avoid_: Prediction, output

**ML model**:
The classic machine-learning approach: word statistics fed to one linear classifier per kept tag.
_Avoid_: Baseline, classic model

**DL model**:
The deep-learning approach: a pre-trained language model fine-tuned to score every kept tag at once.
_Avoid_: Neural model, transformer, BERT

## Deployment

**Data version**:
The dataset a model was trained and tested on: `v1` (the original CSV) or `v2` (the `data-v2` release). Test scores
are only comparable between models of the same data version.
_Avoid_: Dataset version, model version

**Model release**:
The GitHub release `model-<name>` that publishes one model folder as `<name>.zip`, with its metrics in the notes.
Never overwritten.
_Avoid_: Model zip, artifact

**Deployed model**:
A model listed in `deployed_models.txt`, hence included in the Docker image and served on Render.
_Avoid_: Production model, live model
