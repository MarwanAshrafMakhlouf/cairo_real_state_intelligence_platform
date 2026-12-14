import json
import os

import joblib
import pandas as pd
import yaml

from src.evaluation import load_segment
from src.price_range import predict_range
from src.train import exclude_columns
from src.utils import get_logger

logger = get_logger("overprice")


def score_segment(segment: str, config: dict) -> pd.DataFrame:
    """
    Give every listing of a segment a predicted price and range from a model that never
    trained on it, and flag the listings priced above the range.

    Train listings use their out-of-fold prediction. Test listings and price outliers are
    predicted by the final model, which trained on neither.

    Args:
        segment (str): The segment name
        config (dict): The configuration dictionary, with the segment's columns
    Returns:
        pd.DataFrame: The segment's listings with predicted, low, high, price_vs_predicted,
                      above_range and below_range columns
    """
    models_directory = config["models"]["models_directory"]
    try:
        bundle = joblib.load(os.path.join(models_directory, f"{segment}.joblib"))
        with open(os.path.join(models_directory, f"{segment}_range.json")) as f:
            price_range = json.load(f)

        df = load_segment(config, segment)
        oof = pd.read_parquet(os.path.join(config["models"]["results_directory"], f"{segment}_oof.parquet"))
        train = df[df["split"] == "train"]
        test = df[df["split"] == "test"]

        train_scores = pd.DataFrame({"predicted": oof.loc[train.index, "predicted"]})
        train_scores["low"] = train_scores["predicted"] * price_range["low_ratio"]
        train_scores["high"] = train_scores["predicted"] * price_range["high_ratio"]
        scored = pd.concat([
            train.join(train_scores),
            test.join(predict_range(bundle["model"], test, price_range, config)),
        ])

        # price outliers were left out of training, so the final model never saw them either
        all_rows = pd.read_parquet(os.path.join(config["features"]["segments_directory"], f"{segment}.parquet"))
        outliers = all_rows[all_rows["is_price_outlier"]].copy()
        outliers["price"] = outliers["price"].astype(float)
        scored = pd.concat([scored, outliers.join(predict_range(bundle["model"], outliers, price_range, config))],
                           ignore_index=True)

        scored["price_vs_predicted"] = ((scored["price"] / scored["predicted"] - 1) * 100).round(1)
        scored["above_range"] = scored["price"] > scored["high"]
        scored["below_range"] = scored["price"] < scored["low"]
        property_type, transaction = segment.split("_")
        scored.insert(0, "property_type", property_type)
        scored.insert(1, "sale_or_rent", transaction)

        logger.info(
            f"{segment}: scored {len(scored)} listings, {scored['above_range'].sum()} above similar listings "
            f"({scored['above_range'].mean():.1%}), {scored['below_range'].sum()} below")
        return scored
    except Exception as e:
        logger.error(f"Failed to score {segment}: {e}")
        raise


def save_scored(scored: pd.DataFrame, config: dict) -> None:
    path = config["models"]["scored_listings"]
    try:
        # the split columns only matter for training
        scored = scored.drop(columns=["split", "fold", "group_id"])
        scored.to_parquet(path, index=False)
        logger.info(f"Saved {len(scored)} scored listings to '{path}'")
    except Exception as e:
        logger.error(f"Failed to save scored listings to '{path}': {e}")
        raise


def main():
    logger.info("Starting overprice scoring")

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config.yaml: {e}")
        raise

    segments = []
    for segment in config["models"]["segments"]:
        segments.append(score_segment(segment, exclude_columns(config, segment)))

    save_scored(pd.concat(segments, ignore_index=True), config)

    logger.info("Overprice scoring completed successfully")


if __name__ == "__main__":
    main()
