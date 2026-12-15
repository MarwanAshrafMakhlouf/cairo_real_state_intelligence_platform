import json
import os
import sys
from functools import partial

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from src.evaluation import cross_validate, load_segment
from src.train import exclude_columns, fit_predict, prepare_features
from src.utils import get_logger

logger = get_logger("price_range")


def predict_range(model, rows: pd.DataFrame, price_range: dict, config: dict) -> pd.DataFrame:
    """
    Predict a price and the range around it where most similar listings are priced.

    Args:
        model (Pipeline): The fitted segment model
        rows (pd.DataFrame): The listings to price
        price_range (dict): The segment's range, from fit_range
        config (dict): The configuration dictionary, with the segment's columns
    Returns:
        pd.DataFrame: predicted, low and high prices for each listing
    """
    predicted = np.exp(model.predict(prepare_features(rows, config))) * rows["area (m²)"].to_numpy()
    return pd.DataFrame({
        "predicted": predicted,
        "low": predicted * price_range["low_ratio"],
        "high": predicted * price_range["high_ratio"],
    }, index=rows.index)


def predict_district_range(model, rows: pd.DataFrame, weights: np.ndarray, price_range: dict,
                           config: dict) -> dict:
    """
    Predict a price and range for a unit anywhere in a district, when no compound or
    neighborhood is chosen.

    The unit is priced in every location of the district. Around each prediction, asking
    prices spread as the range ratios say: their logs are close to normal, with the ratios as
    the 10th and 90th percentiles. Mixing these spreads, weighted by how many listings each
    location has, gives where similar units across the district are priced. The range is wider
    than for one location, as it also covers the gap between cheap and expensive places.

    Args:
        model (Pipeline): The fitted segment model
        rows (pd.DataFrame): The same unit, one row per location of the district
        weights (np.ndarray): Listings per location
        price_range (dict): The segment's range, from fit_range
        config (dict): The configuration dictionary, with the segment's columns
    Returns:
        dict: predicted (the median), low and high prices, and the prediction per location
    """
    predicted = np.exp(model.predict(prepare_features(rows, config))) * rows["area (m²)"].to_numpy()

    low, high = np.log(price_range["low_ratio"]), np.log(price_range["high_ratio"])
    center = (low + high) / 2
    spread = (high - low) / (norm.ppf(price_range["high_quantile"]) - norm.ppf(price_range["low_quantile"]))
    # 100 evenly spaced percentiles of each location's spread stand in for its listings
    ratios = np.exp(center + spread * norm.ppf(np.linspace(0.005, 0.995, 100)))
    prices = (predicted[:, None] * ratios[None, :]).ravel()
    price_weights = np.repeat(weights / weights.sum(), len(ratios)) / len(ratios)

    order = np.argsort(prices)
    # each price sits at the middle of its own weight, so a single location gives back its own range
    cumulative = np.cumsum(price_weights[order]) - price_weights[order] / 2
    quantiles = np.interp([price_range["low_quantile"], 0.5, price_range["high_quantile"]],
                          cumulative, prices[order])
    return {"predicted": quantiles[1], "low": quantiles[0], "high": quantiles[2],
            "by_location": pd.Series(predicted, index=rows["location"].to_numpy())}


def fit_range(df: pd.DataFrame, segment: str, config: dict) -> dict:
    """
    Measure how far asking prices fall from the model's prediction, and turn that into a range.

    Every train listing is predicted by a model that did not train on it (out-of-fold).
    The 10th and 90th percentiles of asking / predicted give the range's low and high ratios,
    so about 80% of listings like these are priced inside it. The test listings, unseen by
    every model and by the ratios, check that coverage.

    Args:
        df (pd.DataFrame): The segment's listings
        segment (str): The segment name
        config (dict): The configuration dictionary, with the segment's columns
    Returns:
        dict: low_ratio, high_ratio, the quantiles and the coverage on test
    """
    models_directory = config["models"]["models_directory"]
    try:
        bundle = joblib.load(os.path.join(models_directory, f"{segment}.joblib"))
        train = df[df["split"] == "train"]
        test = df[df["split"] == "test"]

        oof = cross_validate(df, partial(fit_predict, name=bundle["name"], params=bundle["params"]), config)
        ratio = train["price"] / oof
        low_quantile, high_quantile = config["models"]["range_quantiles"]
        price_range = {
            "model": bundle["name"],
            "low_quantile": low_quantile,
            "high_quantile": high_quantile,
            "low_ratio": round(float(ratio.quantile(low_quantile)), 4),
            "high_ratio": round(float(ratio.quantile(high_quantile)), 4),
        }

        predicted = predict_range(bundle["model"], test, price_range, config)
        inside = (test["price"] >= predicted["low"]) & (test["price"] <= predicted["high"])
        price_range["test_coverage"] = round(float(inside.mean()), 3)
        price_range["test_above_share"] = round(float((test["price"] > predicted["high"]).mean()), 3)

        with open(os.path.join(models_directory, f"{segment}_range.json"), "w") as f:
            json.dump(price_range, f, indent=2)
        # kept for scoring, so the train listings don't need refitting
        oof.rename("predicted").to_frame().to_parquet(
            os.path.join(config["models"]["results_directory"], f"{segment}_oof.parquet"))

        logger.info(
            f"{segment}: range {price_range['low_ratio']:.2f}x to {price_range['high_ratio']:.2f}x the prediction, "
            f"covers {price_range['test_coverage']:.1%} of test listings, {price_range['test_above_share']:.1%} above")
        return price_range
    except Exception as e:
        logger.error(f"Failed to fit the price range for {segment}: {e}")
        raise


def main(segments: list = None):
    logger.info("Starting price ranges")

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config.yaml: {e}")
        raise

    for segment in segments or config["models"]["segments"]:
        segment_config = exclude_columns(config, segment)
        df = load_segment(segment_config, segment)
        fit_range(df, segment, segment_config)

    logger.info("Price ranges completed successfully")


if __name__ == "__main__":
    main(sys.argv[1:])
