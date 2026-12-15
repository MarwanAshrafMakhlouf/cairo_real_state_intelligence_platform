import os

import toml
import yaml
from huggingface_hub import CommitOperationAdd, HfApi

from src.utils import get_logger

logger = get_logger("upload")


def list_model_files(config: dict) -> list:
    """
    The files the app needs: per segment the model, its price range and its typical
    listing, plus the scored listings for all segments.

    Args:
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        list: Local file paths
    """
    directory = config["models"]["models_directory"]
    files = []
    for segment in config["models"]["segments"]:
        for suffix in [".joblib", "_range.json", "_reference.json"]:
            files.append(os.path.join(directory, f"{segment}{suffix}"))
    files.append(config["models"]["scored_listings"])
    missing = [path for path in files if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"Missing model files, run training and scoring first: {missing}")
    return files


def upload_files(files: list, config: dict) -> None:
    """
    Upload the files to the Hugging Face dataset repo the app reads from, in one commit.

    Args:
        files (list): Local file paths
        config (dict): The configuration dictionary loaded from config.yaml
    """
    try:
        # the same repo the app uses, kept out of git
        secrets = toml.load(os.path.join(".streamlit", "secrets.toml"))
        # the app only reads, so its HF_TOKEN is read-only; uploading needs a separate write token
        api = HfApi(token=secrets["HF_WRITE_TOKEN"])
        folder = config["models"]["hf_folder"]
        operations = [CommitOperationAdd(path_in_repo=f"{folder}/{os.path.basename(path)}", path_or_fileobj=path)
                      for path in files]
        api.create_commit(
            repo_id=secrets["HF_REPO"],
            repo_type=secrets["HF_REPO_TYPE"],
            operations=operations,
            commit_message="Upload price models, ranges and scored listings",
        )
        total_mb = sum(os.path.getsize(path) for path in files) / 1024 ** 2
        logger.info(f"Uploaded {len(files)} files ({total_mb:.1f} MB) to {secrets['HF_REPO']}/{folder}")
    except Exception as e:
        logger.error(f"Failed to upload model files: {e}")
        raise


def main():
    logger.info("Starting upload to Hugging Face")

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config.yaml: {e}")
        raise

    files = list_model_files(config)

    upload_files(files, config)

    logger.info("Upload completed successfully")


if __name__ == "__main__":
    main()
