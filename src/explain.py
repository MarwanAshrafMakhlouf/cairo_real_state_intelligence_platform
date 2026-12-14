import json
import os
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
import yaml

from src.evaluation import load_segment, score
from src.train import exclude_columns, prepare_features
from src.utils import get_logger

# no window: the charts are only saved
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger("explain")


def build_reference(df: pd.DataFrame, config: dict) -> dict:
    """
    The typical listing of a segment, used as the point of comparison when explaining one
    estimate: the most common value of each category and flag, the median of each number.

    Args:
        df (pd.DataFrame): The segment's train listings
        config (dict): The configuration dictionary, with the segment's columns
    Returns:
        dict: One reference value per model input
    """
    X = prepare_features(df, config)
    reference = {}
    for column in X.columns:
        if X[column].dtype == object:
            reference[column] = X[column].mode()[0]
        else:
            reference[column] = float(X[column].median())
    return reference


def explain_listing(model, row: pd.DataFrame, reference: dict, config: dict) -> pd.Series:
    """
    What drives one estimate: each input in turn is set to the typical listing's value,
    and the change in the predicted price per m2 is that input's effect.

    +12 for "finishing" means this listing's finishing makes it 12% more expensive per m2
    than it would be with the most common finishing, everything else unchanged.

    Args:
        model (Pipeline): The fitted segment model
        row (pd.DataFrame): One listing
        reference (dict): The typical listing, from build_reference
        config (dict): The configuration dictionary, with the segment's columns
    Returns:
        pd.Series: The effect of each input in percent, largest first
    """
    X = prepare_features(row, config)
    predicted = model.predict(X)[0]
    effects = {}
    for column in X.columns:
        swapped = X.copy()
        swapped[column] = reference[column]
        # the model predicts log price per m2, so a difference in logs is a ratio of prices
        effects[column] = (np.exp(predicted - model.predict(swapped)[0]) - 1) * 100
    effects = pd.Series(effects).round(1)
    return effects[effects.abs().sort_values(ascending=False).index]


def permutation_importance(model, test: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Which inputs the model relies on: each input is shuffled across the test listings in
    turn, breaking its link with the price, and the rise in typical error is its importance.

    Args:
        model (Pipeline): The fitted segment model
        test (pd.DataFrame): The segment's test listings
        config (dict): The configuration dictionary, with the segment's columns
    Returns:
        pd.DataFrame: The inputs with the rise in typical error (points), largest first
    """
    X = prepare_features(test, config)
    rng = np.random.default_rng(config["features"]["random_seed"])
    n_repeats = config["models"]["importance_repeats"]

    def typical_error(inputs: pd.DataFrame) -> float:
        predicted = np.exp(model.predict(inputs)) * test["area (m²)"].to_numpy()
        return score(test["price"], pd.Series(predicted, index=test.index))["typical_error"]

    base = typical_error(X)
    rises = []
    for column in X.columns:
        errors = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            errors.append(typical_error(shuffled))
        rises.append({"feature": column, "error_rise": round(np.mean(errors) - base, 2)})
    return pd.DataFrame(rises).sort_values("error_rise", ascending=False)


def explain_segment(segment: str, config: dict) -> pd.DataFrame:
    """
    Rank a segment model's inputs by importance on the test listings, save the ranking and
    a bar chart, and save the typical listing used to explain single estimates.

    Args:
        segment (str): The segment name
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.DataFrame: The importance ranking
    """
    directory = config["models"]["results_directory"]
    try:
        config = exclude_columns(config, segment)
        bundle = joblib.load(os.path.join(config["models"]["models_directory"], f"{segment}.joblib"))
        df = load_segment(config, segment)
        train = df[df["split"] == "train"]
        test = df[df["split"] == "test"]

        importance = permutation_importance(bundle["model"], test, config)
        importance.to_csv(os.path.join(directory, f"{segment}_importance.csv"), index=False)

        top = importance.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top["feature"], top["error_rise"], color="#185FA5")
        ax.set_xlabel("Rise in typical error when shuffled (points)")
        ax.set_title(f"{segment.replace('_', ' ').title()}: what the model relies on ({bundle['name']})")
        fig.tight_layout()
        fig.savefig(os.path.join(directory, f"{segment}_importance.png"), dpi=120)
        plt.close(fig)

        reference = build_reference(train, config)
        with open(os.path.join(config["models"]["models_directory"], f"{segment}_reference.json"), "w",
                  encoding="utf-8") as f:
            json.dump(reference, f, indent=2, ensure_ascii=False)

        example = explain_listing(bundle["model"], test.head(1), reference, config)
        logger.info(f"{segment}: top inputs {importance.head(5).to_dict('records')}")
        logger.info(f"{segment}: example estimate, largest effects in % {example.head(5).to_dict()}")
        return importance
    except Exception as e:
        logger.error(f"Failed to explain {segment} model: {e}")
        raise


def main(segments: list = None):
    logger.info("Starting model explanations")

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config.yaml: {e}")
        raise

    for segment in segments or config["models"]["segments"]:
        explain_segment(segment, config)

    logger.info("Model explanations completed successfully")


if __name__ == "__main__":
    main(sys.argv[1:])
