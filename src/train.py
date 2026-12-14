import os
import sys
from functools import partial

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from src.evaluation import evaluate, load_segment, predict_baseline
from src.utils import get_logger

logger = get_logger("train")


def prepare_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Select the model inputs and give them plain types scikit-learn accepts.

    Missing categories become "unknown", as a missing value is information here (a seller
    who doesn't state the finishing is usually selling a finished unit). Size enters as its
    log, matching the log price per m2 target.

    Args:
        df (pd.DataFrame): The segment's listings
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.DataFrame: The model inputs
    """
    models = config["models"]
    flags = config["data_source"]["real_estate_website"]["features_list"] + models["flag_columns"]
    categories = models["category_columns"] + models["target_encoded_columns"]

    X = pd.DataFrame(index=df.index)
    for column in models["numeric_columns"]:
        X[column] = df[column].astype(float)
    X["area (m²)"] = np.log(X["area (m²)"])
    for column in flags:
        X[column] = df[column].fillna(False).astype(int)
    for column in categories:
        X[column] = df[column].astype(object).fillna("unknown").astype(str)
    return X


def build_model(name: str, config: dict) -> Pipeline:
    """
    Build one candidate model as a pipeline from raw inputs to log price per m2.

    Args:
        name (str): One of the names in config models.candidates
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        Pipeline: The unfitted model
    """
    models = config["models"]
    seed = config["features"]["random_seed"]
    numeric = models["numeric_columns"] + config["data_source"]["real_estate_website"]["features_list"] + models["flag_columns"]
    categories = models["category_columns"]
    target_encoded = models["target_encoded_columns"]
    # cross-fitted inside fit, so a listing's own price never feeds its encoding
    target_encoder = TargetEncoder(target_type="continuous", random_state=seed)

    if name == "ridge":
        encoder = ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
            ("target", target_encoder, target_encoded),
        ])
        regressor = Ridge(alpha=1.0)
    elif name == "random_forest":
        encoder = ColumnTransformer([
            ("numeric", "passthrough", numeric),
            ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categories),
            ("target", target_encoder, target_encoded),
        ])
        regressor = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                          n_jobs=-1, random_state=seed)
    elif name == "gradient_boosting":
        encoder = ColumnTransformer([
            ("numeric", "passthrough", numeric),
            ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), categories),
            ("target", target_encoder, target_encoded),
        ], verbose_feature_names_out=False)
        encoder.set_output(transform="pandas")
        regressor = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, categorical_features=categories,
                                                  random_state=seed)
    else:
        raise ValueError(f"Unknown model '{name}'")
    return Pipeline([("encoder", encoder), ("regressor", regressor)])


def fit_predict(train: pd.DataFrame, rows: pd.DataFrame, config: dict, name: str) -> np.ndarray:
    """
    Fit a candidate on the training rows and predict prices for other rows.

    The model learns log price per m2: location sets a price per m2 far more than size does,
    and the log keeps the expensive tail from dominating the fit.

    Args:
        train (pd.DataFrame): The rows to fit on
        rows (pd.DataFrame): The rows to predict
        config (dict): The configuration dictionary loaded from config.yaml
        name (str): The candidate's name
    Returns:
        np.ndarray: The predicted prices
    """
    model = build_model(name, config)
    model.fit(prepare_features(train, config), np.log(train["price"] / train["area (m²)"]))
    return np.exp(model.predict(prepare_features(rows, config))) * rows["area (m²)"].to_numpy()


def compare_candidates(df: pd.DataFrame, segment: str, config: dict) -> str:
    """
    Score the baseline and every candidate on the segment and pick the best candidate by its
    cross-validation typical error. The test set is scored too, but never used to choose.

    Args:
        df (pd.DataFrame): The segment's listings
        segment (str): The segment name
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        str: The name of the best candidate
    """
    try:
        results = {"baseline": evaluate(df, predict_baseline, "baseline", segment, config)}
        for name in config["models"]["candidates"]:
            results[name] = evaluate(df, partial(fit_predict, name=name), name, segment, config)

        comparison = pd.DataFrame({name: {f"{part}_{metric}": value
                                          for part, scores in result.items()
                                          for metric, value in scores.items()}
                                   for name, result in results.items()}).T
        path = os.path.join(config["models"]["results_directory"], f"{segment}_comparison.csv")
        comparison.to_csv(path)

        best = comparison.drop(index="baseline")["cv_typical_error"].astype(float).idxmin()
        logger.info(f"{segment}: best candidate is {best}\n{comparison.to_string()}")
        return best
    except Exception as e:
        logger.error(f"Failed to compare candidates on {segment}: {e}")
        raise


def save_model(df: pd.DataFrame, segment: str, name: str, config: dict) -> None:
    """
    Fit the chosen candidate on all train rows and save it.

    Args:
        df (pd.DataFrame): The segment's listings
        segment (str): The segment name
        name (str): The chosen candidate
        config (dict): The configuration dictionary loaded from config.yaml
    """
    directory = config["models"]["models_directory"]
    try:
        os.makedirs(directory, exist_ok=True)
        train = df[df["split"] == "train"]
        model = build_model(name, config)
        model.fit(prepare_features(train, config), np.log(train["price"] / train["area (m²)"]))
        path = os.path.join(directory, f"{segment}.joblib")
        joblib.dump({"name": name, "model": model}, path)
        logger.info(f"Saved {segment} {name} model, fitted on {len(train)} rows, to '{path}'")
    except Exception as e:
        logger.error(f"Failed to save {segment} model: {e}")
        raise


def main(segment: str):
    logger.info(f"Starting training for {segment}")

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config.yaml: {e}")
        raise

    df = load_segment(config, segment)

    best = compare_candidates(df, segment, config)

    save_model(df, segment, best, config)

    logger.info(f"Training for {segment} completed successfully")


if __name__ == "__main__":
    main(sys.argv[1])
