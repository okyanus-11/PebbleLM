from huggingface_hub import HfApi

OWNER = "okyanus-11"
SHOWCASE_ID = f"{OWNER}/PebbleLM-Showcase"
DATASET_ID = f"{OWNER}/PebbleLM-Eval"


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


if __name__ == "__main__":
    main()
