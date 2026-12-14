import os
import re

import pandas as pd
import yaml

from src.utils import get_logger

logger = get_logger("features")


def load_data(config: dict) -> pd.DataFrame:
    path = config["features"]["input_dataset"]
    try:
        df = pd.read_parquet(path)
        logger.info(f"Loaded cleaned data from '{path}' — shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Failed to load data from '{path}': {e}")
        raise


def drop_unused_columns(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    # deposit, insurance and price_tier are computed from the price, so they must never reach a model
    cols = config["features"]["leakage_columns"] + config["features"]["unused_columns"]
    try:
        df = df.drop(columns=cols)
        logger.info(f"Dropped columns: {cols}")
        return df
    except Exception as e:
        logger.error(f"Failed to drop unused columns: {e}")
        raise


def keep_monthly_rent(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Keep sales and monthly rentals only, so every rent price is on the same scale.

    Daily, weekly and yearly rentals are too few to model (~360 rows) and their prices
    are not comparable with monthly ones. Some listings labelled monthly are daily
    rentals: their title offers the unit daily and the price is far too low for a month.

    Args:
        df (pd.DataFrame): The cleaned listings
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.DataFrame: The listings without non-monthly rentals and without the rental frequency column
    """
    try:
        rent = df["sale_or_rent"] == "rent"
        not_monthly = rent & (df["rental frequency"] != "monthly").fillna(True)

        says_daily = df["title"].str.contains(r"\bdaily\b|يومي|باليوم", case=False, regex=True).fillna(False)
        # titles offering "daily and monthly" can carry either price, so only low prices are daily
        is_cheap = df["price"] < config["features"]["max_daily_price"]
        mislabelled = rent & ~not_monthly & says_daily & is_cheap

        df = df[~(not_monthly | mislabelled)].drop(columns="rental frequency")
        logger.info(f"Dropped {not_monthly.sum()} non-monthly and {mislabelled.sum()} mislabelled daily rentals")
        return df
    except Exception as e:
        logger.error(f"Failed to keep monthly rentals: {e}")
        raise


def recover_compounds(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Fill missing neighborhoods with compound names found in the title.

    Only the compounds that the location tree lists under the listing's own area are searched,
    so a name can't be matched in the wrong district.

    Args:
        df (pd.DataFrame): The listings
        config (dict): The configuration dictionary, with the district > area > neighborhood tree
    Returns:
        pd.DataFrame: The listings with more neighborhoods filled
    """
    try:
        df = df.copy()
        # encoding artifact from scraping
        df["area"] = df["area"].str.replace("Lï¿½Avenir", "L'Avenir", regex=False)
        title = df["title"].fillna("").str.lower()
        missing = df["neighborhood"].isna()

        for district in config["locations"]:
            for area in district["areas"]:
                in_area = missing & (df["district"] == district["district"]) & (df["area"] == area["name"])
                # shortest names first, so "West Arabella" overwrites "Arabella"
                for place in sorted(area["neighborhoods"], key=lambda p: len(p["name"])):
                    name = place["name"].lower().replace(" compound", "").strip()
                    found = title[in_area].str.contains(rf"\b{re.escape(name)}\b", regex=True)
                    df.loc[found[found].index, "neighborhood"] = place["name"]

        recovered = (missing & df["neighborhood"].notna()).sum()
        logger.info(f"Recovered {recovered} neighborhoods from compound names in titles")
        return df
    except Exception as e:
        logger.error(f"Failed to recover compounds: {e}")
        raise


def recover_phases(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing neighborhoods with Madinaty and Rehab City phases written in the title.

    Madinaty phases are written as B1 to B15 (or ب1), Rehab City phases as "phase 3",
    "3rd phase" or "third phase". Both are named the same way as in the location tree.

    Args:
        df (pd.DataFrame): The listings
    Returns:
        pd.DataFrame: The listings with more neighborhoods filled
    """
    try:
        df = df.copy()
        title = df["title"].fillna("").str.lower()
        missing = df["neighborhood"].isna()

        # in Madinaty a known area (like Privado) is already more specific than the phase
        madinaty = missing & (df["district"] == "Madinaty") & df["area"].isna()
        phase = title[madinaty].str.extract(r"\b[bب][\s\-]?(\d{1,2})\b")[0]
        phase = phase[pd.to_numeric(phase).between(1, 15)]
        df.loc[phase.index, "neighborhood"] = "Madinaty B" + phase

        ordinals = ["first", "second", "third", "fourth", "fifth",
                    "sixth", "seventh", "eighth", "ninth", "tenth"]
        rehab = missing & (df["area"] == "Rehab City")
        words = "|".join(ordinals)
        parts = title[rehab].str.extract(
            rf"phase\s*(\d{{1,2}})\b|\b(\d{{1,2}})(?:st|nd|rd|th)\s+phase|\b({words})\s+phase")
        word_numbers = parts[2].map({word: str(i) for i, word in enumerate(ordinals, 1)})
        phase = parts[0].fillna(parts[1]).fillna(word_numbers)
        phase = phase[pd.to_numeric(phase).between(1, 10)]
        df.loc[phase.index, "neighborhood"] = [f"{ordinals[int(n) - 1].title()} Phase" for n in phase]

        recovered = (missing & df["neighborhood"].notna()).sum()
        logger.info(f"Recovered {recovered} neighborhoods from Madinaty and Rehab City phases in titles")
        return df
    except Exception as e:
        logger.error(f"Failed to recover phases: {e}")
        raise


def save_segments(df: pd.DataFrame, config: dict) -> None:
    """
    Save one table per segment (property type x sale or rent), as the four segments
    have very different price scales and are modeled separately.

    Args:
        df (pd.DataFrame): The listings
        config (dict): The configuration dictionary loaded from config.yaml
    """
    directory = config["features"]["segments_directory"]
    try:
        os.makedirs(directory, exist_ok=True)
        for (property_type, transaction), segment in df.groupby(["property_type", "sale_or_rent"]):
            segment = segment.drop(columns=["property_type", "sale_or_rent"])
            # level_clean mixes floor numbers and words like "ground"
            segment["level_clean"] = segment["level_clean"].astype("string")
            path = os.path.join(directory, f"{property_type}_{transaction}.parquet")
            segment.to_parquet(path, index=False)
            logger.info(f"Saved {len(segment)} rows to '{path}'")
    except Exception as e:
        logger.error(f"Failed to save segments to '{directory}': {e}")
        raise


def main():
    logger.info("Starting feature engineering")

    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config.yaml: {e}")
        raise

    df = load_data(config)

    df = drop_unused_columns(df, config)

    df = keep_monthly_rent(df, config)

    df = recover_compounds(df, config)
    df = recover_phases(df)
    # a null neighborhood usually means the area is already the compound
    df["location"] = df["neighborhood"].fillna(df["area"]).fillna(df["district"])

    save_segments(df, config)

    logger.info("Feature engineering completed successfully")


if __name__ == "__main__":
    main()
