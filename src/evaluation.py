import os
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from src.utils import get_logger

logger = get_logger("evaluation")


def load_segment(config: dict, segment: str) -> pd.DataFrame:
    """
    Load one segment table, without its price outliers.

    Outliers have prices implausible for their location: training on them teaches noise,
    and scoring on them measures the data error, not the model.

    Args:
        config (dict): The configuration dictionary loaded from config.yaml
        segment (str): The segment name, e.g. "apartments_sale"
    Returns:
        pd.DataFrame: The segment's listings
    """
    path = os.path.join(config["features"]["segments_directory"], f"{segment}.parquet")
    try:
        df = pd.read_parquet(path)
        n_outliers = df["is_price_outlier"].sum()
        df = df[~df["is_price_outlier"]].reset_index(drop=True)
        df["price"] = df["price"].astype(float)
        logger.info(f"Loaded {segment}: {len(df)} rows, {n_outliers} price outliers left out")
        return df
    except Exception as e:
        logger.error(f"Failed to load segment from '{path}': {e}")
        raise


def predict_baseline(train: pd.DataFrame, rows: pd.DataFrame, config: dict) -> np.ndarray:
    """
    The baseline to beat: the median price per m2 of the listing's location in the
    training rows, times its size. Locations with too few rows fall back to the district,
    then to the whole segment.

    Args:
        train (pd.DataFrame): The rows the medians come from
        rows (pd.DataFrame): The rows to predict
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        np.ndarray: The predicted prices
    """
    min_rows = config["features"]["min_location_rows"]
    per_m2 = train["price"] / train["area (m²)"]
    typical = pd.Series(np.nan, index=rows.index)
    for level in ["location", "district"]:
        stats = per_m2.groupby(train[level]).agg(["median", "size"])
        medians = stats.loc[stats["size"] >= min_rows, "median"]
        typical = typical.fillna(rows[level].map(medians).astype(float))
    typical = typical.fillna(per_m2.median())
    return (typical * rows["area (m²)"]).to_numpy()


def cross_validate(df: pd.DataFrame, fit_predict: Callable, config: dict) -> pd.Series:
    """
    Out-of-fold predictions for the train rows: each fold is predicted by a model fitted
    on the other folds, so no listing is ever predicted by a model that saw it.

    Args:
        df (pd.DataFrame): The segment's listings, with split and fold columns
        fit_predict (Callable): Takes (train rows, rows to predict, config), returns predicted prices
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.Series: The predicted price for every train row
    """
    train = df[df["split"] == "train"]
    predictions = pd.Series(np.nan, index=train.index)
    for fold in sorted(train["fold"].unique()):
        is_valid = train["fold"] == fold
        predictions[is_valid] = fit_predict(train[~is_valid], train[is_valid], config)
    return predictions


def score(actual: pd.Series, predicted: pd.Series) -> dict:
    """
    Score predicted prices against the asking prices.

    Args:
        actual (pd.Series): The asking prices
        predicted (pd.Series): The predicted prices
    Returns:
        dict: typical_error (median absolute % error, the headline metric), mean_error
              (mean absolute % error), within_10 and within_20 (share of listings predicted
              within 10% and 20%), r2_log (R² on log price) and rows
    """
    error = (predicted - actual).abs() / actual
    log_actual, log_predicted = np.log(actual), np.log(predicted)
    spread = ((log_actual - log_actual.mean()) ** 2).sum()
    # a district with one listing, or identical prices, has no spread to explain
    r2_log = 1 - ((log_actual - log_predicted) ** 2).sum() / spread if spread > 0 else np.nan
    return {
        "typical_error": round(float(error.median()) * 100, 1),
        "mean_error": round(float(error.mean()) * 100, 1),
        "within_10": round(float((error <= 0.10).mean()) * 100, 1),
        "within_20": round(float((error <= 0.20).mean()) * 100, 1),
        "r2_log": round(float(r2_log), 3),
        "rows": len(actual),
    }


def score_by_district(rows: pd.DataFrame, predicted: pd.Series) -> pd.DataFrame:
    """
    Score each district separately, as New Cairo dominates the data and can hide weak districts.

    Args:
        rows (pd.DataFrame): The scored listings
        predicted (pd.Series): Their predicted prices, on the same index
    Returns:
        pd.DataFrame: One row per district, most listings first
    """
    scores = []
    for district, group in rows.groupby("district"):
        scores.append({"district": district, **score(group["price"], predicted[group.index])})
    return pd.DataFrame(scores).sort_values("rows", ascending=False)


def evaluate(df: pd.DataFrame, fit_predict: Callable, name: str, segment: str, config: dict) -> dict:
    """
    Score a model on a segment: out-of-fold on the train rows, and on the test rows with a
    model fitted on all train rows. Saves the overall and per-district scores.

    Args:
        df (pd.DataFrame): The segment's listings
        fit_predict (Callable): Takes (train rows, rows to predict, config), returns predicted prices
        name (str): The model name, used in the saved file names
        segment (str): The segment name
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        dict: The overall cross-validation and test scores
    """
    directory = config["models"]["results_directory"]
    try:
        os.makedirs(directory, exist_ok=True)
        train = df[df["split"] == "train"]
        test = df[df["split"] == "test"]

        cv_predicted = cross_validate(df, fit_predict, config)
        test_predicted = pd.Series(fit_predict(train, test, config), index=test.index)

        scores = {
            "cv": score(train["price"], cv_predicted),
            "test": score(test["price"], test_predicted),
        }
        pd.DataFrame(scores).T.to_csv(os.path.join(directory, f"{segment}_{name}_scores.csv"))
        by_district = score_by_district(train, cv_predicted)
        by_district.to_csv(os.path.join(directory, f"{segment}_{name}_by_district.csv"), index=False)

        logger.info(f"{segment} {name} — cv: {scores['cv']}")
        logger.info(f"{segment} {name} — test: {scores['test']}")
        return scores
    except Exception as e:
        logger.error(f"Failed to evaluate {name} on {segment}: {e}")
        raise


def main():
    logger.info("Starting baseline evaluation")

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config.yaml: {e}")
        raise

    for segment in config["models"]["segments"]:
        df = load_segment(config, segment)
        evaluate(df, predict_baseline, "baseline", segment, config)

    logger.info("Baseline evaluation completed successfully")


if __name__ == "__main__":
    main()
