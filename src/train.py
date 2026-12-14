import copy
import json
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
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from src.evaluation import cross_validate, evaluate, load_segment, predict_baseline, score
from src.utils import get_logger

logger = get_logger("train")


def exclude_columns(config: dict, segment: str) -> dict:
    """
    Remove the columns listed for this segment in models.excluded_columns from the model's
    column lists. Floor level, for example, is "independent unit" for every villa.

    Args:
        config (dict): The configuration dictionary loaded from config.yaml
        segment (str): The segment name
    Returns:
        dict: A copy of the configuration with the columns removed
    """
    config = copy.deepcopy(config)
    excluded = config["models"].get("excluded_columns", {}).get(segment, [])
    for key in ["numeric_columns", "flag_columns", "category_columns", "target_encoded_columns"]:
        config["models"][key] = [column for column in config["models"][key] if column not in excluded]
    logger.info(f"{segment}: excluded columns {excluded}")
    return config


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


def build_model(name: str, config: dict, params: dict = None) -> Pipeline:
    """
    Build one candidate model as a pipeline from raw inputs to log price per m2.

    Args:
        name (str): One of the names in config models.candidates
        config (dict): The configuration dictionary loaded from config.yaml
        params (dict): Regressor parameters that replace the defaults, e.g. from tuning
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
    regressor.set_params(**(params or {}))
    return Pipeline([("encoder", encoder), ("regressor", regressor)])


def fit_predict(train: pd.DataFrame, rows: pd.DataFrame, config: dict, name: str, params: dict = None) -> np.ndarray:
    """
    Fit a candidate on the training rows and predict prices for other rows.

    The model learns log price per m2: location sets a price per m2 far more than size does,
    and the log keeps the expensive tail from dominating the fit.

    Args:
        train (pd.DataFrame): The rows to fit on
        rows (pd.DataFrame): The rows to predict
        config (dict): The configuration dictionary loaded from config.yaml
        name (str): The candidate's name
        params (dict): Regressor parameters that replace the defaults
    Returns:
        np.ndarray: The predicted prices
    """
    model = build_model(name, config, params)
    model.fit(prepare_features(train, config), np.log(train["price"] / train["area (m²)"]))
    return np.exp(model.predict(prepare_features(rows, config))) * rows["area (m²)"].to_numpy()


def tune_candidates(df: pd.DataFrame, segment: str, config: dict) -> dict:
    """
    Grid-search the parameters of every candidate that has a search space in config,
    scoring each setting by its cross-validation typical error on the grouped folds.

    Args:
        df (pd.DataFrame): The segment's listings
        segment (str): The segment name
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        dict: The best parameters for each candidate (empty for candidates without a search space)
    """
    directory = config["models"]["results_directory"]
    try:
        os.makedirs(directory, exist_ok=True)
        train = df[df["split"] == "train"]
        best_params = {name: {} for name in config["models"]["candidates"]}
        trials = []

        for name, grid in config["models"]["search"].items():
            best_error = np.inf
            for params in ParameterGrid(grid):
                predicted = cross_validate(df, partial(fit_predict, name=name, params=params), config)
                error = score(train["price"], predicted)["typical_error"]
                trials.append({"model": name, **params, "cv_typical_error": error})
                logger.info(f"{segment} {name} {params}: {error}%")
                if error < best_error:
                    best_error, best_params[name] = error, params
            logger.info(f"{segment} {name} best: {best_params[name]} at {best_error}%")

        pd.DataFrame(trials).to_csv(os.path.join(directory, f"{segment}_tuning.csv"), index=False)
        with open(os.path.join(directory, f"{segment}_params.json"), "w") as f:
            json.dump(best_params, f, indent=2)
        return best_params
    except Exception as e:
        logger.error(f"Failed to tune candidates on {segment}: {e}")
        raise


def compare_candidates(df: pd.DataFrame, segment: str, config: dict, params: dict) -> list:
    """
    Score the baseline and every candidate on the segment and rank the candidates by their
    cross-validation typical error. The test set is scored too, but never used to choose.

    Args:
        df (pd.DataFrame): The segment's listings
        segment (str): The segment name
        config (dict): The configuration dictionary loaded from config.yaml
        params (dict): The tuned parameters for each candidate
    Returns:
        list: The candidate names, best first
    """
    try:
        results = {"baseline": evaluate(df, predict_baseline, "baseline", segment, config)}
        for name in config["models"]["candidates"]:
            results[name] = evaluate(df, partial(fit_predict, name=name, params=params[name]), name, segment, config)

        comparison = pd.DataFrame({name: {f"{part}_{metric}": value
                                          for part, scores in result.items()
                                          for metric, value in scores.items()}
                                   for name, result in results.items()}).T
        path = os.path.join(config["models"]["results_directory"], f"{segment}_comparison.csv")
        comparison.to_csv(path)

        ranking = comparison.drop(index="baseline")["cv_typical_error"].astype(float).sort_values().index.tolist()
        logger.info(f"{segment}: candidates ranked {ranking}\n{comparison.to_string()}")
        return ranking
    except Exception as e:
        logger.error(f"Failed to compare candidates on {segment}: {e}")
        raise


def compare_combined(df: pd.DataFrame, segment: str, name: str, params: dict, config: dict) -> tuple:
    """
    Train the chosen candidate on this segment together with a related, larger segment
    (villa rentals with apartment rentals), with property_type as a feature, and score it
    on this segment's rows only, using the same folds and test rows as the segment's own model.

    Args:
        df (pd.DataFrame): The segment's listings
        segment (str): The segment name
        name (str): The candidate chosen for the segment
        params (dict): Its tuned parameters
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        tuple: (combined listings, configuration with property_type added, cv and test scores)
    """
    partner = config["models"]["combined_with"][segment]
    try:
        partner_df = load_segment(config, partner)
        df = df.assign(property_type=segment.split("_")[0])
        partner_df = partner_df.assign(property_type=partner.split("_")[0])
        combined = pd.concat([df, partner_df], ignore_index=True)
        combined_config = copy.deepcopy(config)
        combined_config["models"]["category_columns"] = config["models"]["category_columns"] + ["property_type"]

        is_own = combined["property_type"] == segment.split("_")[0]
        train = combined[combined["split"] == "train"]
        own_train = train[is_own[train.index]]
        cv_predicted = pd.Series(np.nan, index=own_train.index)
        for fold in sorted(own_train["fold"].unique()):
            is_valid = own_train["fold"] == fold
            fit_rows = train[train["fold"] != fold]
            cv_predicted[is_valid] = fit_predict(fit_rows, own_train[is_valid], combined_config, name, params)

        own_test = combined[(combined["split"] == "test") & is_own]
        test_predicted = pd.Series(fit_predict(train, own_test, combined_config, name, params), index=own_test.index)

        scores = {"cv": score(own_train["price"], cv_predicted), "test": score(own_test["price"], test_predicted)}
        pd.DataFrame(scores).T.to_csv(
            os.path.join(config["models"]["results_directory"], f"{segment}_combined_{name}_scores.csv"))
        logger.info(f"{segment} combined with {partner} — cv: {scores['cv']}")
        logger.info(f"{segment} combined with {partner} — test: {scores['test']}")
        return combined, combined_config, scores
    except Exception as e:
        logger.error(f"Failed to compare {segment} combined with {partner}: {e}")
        raise


def save_model(df: pd.DataFrame, segment: str, name: str, params: dict, config: dict) -> bool:
    """
    Fit a candidate on all train rows and save it, compressed, with the column lists it was
    trained on. A model larger than models.max_model_mb is not kept: the app has to download
    and hold all four models in memory on a small server.

    Args:
        df (pd.DataFrame): The segment's listings
        segment (str): The segment name
        name (str): The chosen candidate
        params (dict): Its tuned parameters
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        bool: True if the model was small enough and saved
    """
    directory = config["models"]["models_directory"]
    try:
        os.makedirs(directory, exist_ok=True)
        train = df[df["split"] == "train"]
        model = build_model(name, config, params)
        model.fit(prepare_features(train, config), np.log(train["price"] / train["area (m²)"]))
        path = os.path.join(directory, f"{segment}.joblib")
        # segments use different columns (rentals have no payment option), so each model carries its own lists
        columns = {key: config["models"][key] for key in
                   ["numeric_columns", "flag_columns", "category_columns", "target_encoded_columns"]}
        columns["amenity_columns"] = config["data_source"]["real_estate_website"]["features_list"]
        joblib.dump({"name": name, "params": params, "columns": columns, "model": model}, path, compress=3)

        size_mb = os.path.getsize(path) / 1024 ** 2
        if size_mb > config["models"]["max_model_mb"]:
            os.remove(path)
            logger.warning(f"{segment} {name} model is {size_mb:.0f} MB, over the limit, not kept")
            return False
        logger.info(f"Saved {segment} {name} model ({size_mb:.1f} MB), fitted on {len(train)} rows, to '{path}'")
        return True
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

    config = exclude_columns(config, segment)
    df = load_segment(config, segment)

    params = tune_candidates(df, segment, config)

    ranking = compare_candidates(df, segment, config, params)
    own = pd.read_csv(os.path.join(config["models"]["results_directory"], f"{segment}_comparison.csv"), index_col=0)

    # the best candidate that is small enough to deploy
    for name in ranking:
        model_df, model_config = df, config
        if segment in config["models"].get("combined_with", {}):
            combined, combined_config, scores = compare_combined(df, segment, name, params[name], config)
            # chosen on cross-validation, like the candidates; the test score is only reported
            if scores["cv"]["typical_error"] < own.loc[name, "cv_typical_error"]:
                logger.info(f"{segment}: the combined {name} model is better, using it")
                model_df, model_config = combined, combined_config
        if save_model(model_df, segment, name, params[name], model_config):
            break
    else:
        raise ValueError(f"No {segment} candidate fits within {config['models']['max_model_mb']} MB")

    logger.info(f"Training for {segment} completed successfully")


if __name__ == "__main__":
    main(sys.argv[1])
