from huggingface_hub import HfApi

OWNER = "okyanus-11"
SPACE_ID = f"{OWNER}/PebbleLM-Playground"
DATASET_ID = f"{OWNER}/PebbleLM-Eval"


def main() -> None:
    api = HfApi()
    api.whoami()

    api.create_repo(
        repo_id=SPACE_ID,
        repo_type="space",
        space_sdk="gradio",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=SPACE_ID,
        repo_type="space",
        folder_path="spaces/pebblelm-playground",
        commit_message="Publish PebbleLM Playground",
    )
    print(f"Published Space: https://huggingface.co/spaces/{SPACE_ID}")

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


if __name__ == "__main__":
    main()
