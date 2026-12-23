from huggingface_hub import HfApi

OWNER = "okyanus-11"
MODEL_ID = f"{OWNER}/PebbleLM"
SHOWCASE_ID = f"{OWNER}/PebbleLM-Showcase"
DATASET_ID = f"{OWNER}/PebbleLM-Eval"
ANNOUNCEMENT_TITLE = "PebbleLM update: showcase, evaluation prompts, and community feedback"

ANNOUNCEMENT = """Hi everyone! I'm sharing an update to PebbleLM, an open-source project exploring local AI and practical machine-learning tooling.

PebbleLM includes a CPU-oriented terminal assistant with local memory and document retrieval, plus a separate educational NumPy Transformer implementation for experimenting with training and evaluation.

The published Pebble 1.0 chat weights are a Q4_K_S quantization of Qwen2.5-1.5B-Instruct. They were not trained or fine-tuned from scratch by this project; the model card documents their provenance and attribution.

Project links:
- Model: https://huggingface.co/okyanus-11/PebbleLM
- Project showcase: https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase
- Source code: https://github.com/okyanus-11/PebbleLM
- Evaluation prompts: https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval
- External ARC-Challenge report: https://weightforge.ai/r/j5k-esygwxuiWzaojIoCcQ

The initial external ARC-Challenge result was 44.5% across 1,172 samples. A controlled comparison with the upstream checkpoint is still pending, so this is not evidence of superiority.

I'd appreciate independent feedback on installation, CPU performance, response quality, documentation, and bugs. Please share your hardware, operating system, runtime, and reproducible steps when reporting a problem. Please do not post private prompts or personal information.

Thanks for taking a look!
"""


def main() -> None:
    api = HfApi()
    api.whoami()

    api.create_repo(
        repo_id=DATASET_ID,
        repo_type="dataset",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=DATASET_ID,
        repo_type="dataset",
        folder_path="evaluation",
        commit_message="Publish PebbleLM evaluation prompt set",
    )
    print(f"Published dataset: https://huggingface.co/datasets/{DATASET_ID}")

    api.create_repo(
        repo_id=SHOWCASE_ID,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=SHOWCASE_ID,
        repo_type="space",
        folder_path="spaces/pebblelm-showcase",
        commit_message="Publish PebbleLM static project showcase",
    )
    print(f"Published static Space: https://huggingface.co/spaces/{SHOWCASE_ID}")

    discussions = api.get_repo_discussions(
        repo_id=MODEL_ID,
        repo_type="model",
        discussion_type="discussion",
    )
    if any(item.title == ANNOUNCEMENT_TITLE for item in discussions):
        print("Community announcement already exists; skipping duplicate.")
    else:
        discussion = api.create_discussion(
            repo_id=MODEL_ID,
            repo_type="model",
            title=ANNOUNCEMENT_TITLE,
            description=ANNOUNCEMENT,
        )
        print(f"Published community announcement: #{discussion.num}")


if __name__ == "__main__":
    main()
