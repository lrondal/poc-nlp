"""The Hugging Face source of `data-v2`: one shard of a Stack Overflow data dump, pinned to a revision."""

from tag_train.dataset import Source, hf_posts

HF_DATASET = "mikex86/stackoverflow-posts"
# Commit of the dataset repository; the shard holds the posts from September 2022 to January 2023.
HF_REVISION = "9e791fe8997879cf127e2a0b006bad3484bbda32"
HF_SHARD = "stackoverflow-posts-00057-of-00058.parquet"
COLUMNS = ["Id", "PostTypeId", "Title", "Tags", "ContentLicense"]


def load_hf_source() -> Source:
    """Download the pinned shard (cached by `huggingface_hub`) and convert its questions to the common schema."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_DATASET, HF_SHARD, repo_type="dataset", revision=HF_REVISION)
    dump = pq.read_table(path, columns=COLUMNS).to_pandas()
    questions = dump[dump["PostTypeId"] == 1]
    licences = ", ".join(sorted(questions["ContentLicense"].dropna().unique()))
    return Source(
        "hf",
        hf_posts(questions),
        origin=f"https://huggingface.co/datasets/{HF_DATASET} ({HF_SHARD})",
        revision=HF_REVISION,
        licence=f"{licences} (Stack Overflow content, licence of each post in ContentLicense)",
        sampled=True,
    )
