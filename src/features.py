import os
import re

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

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


def strip_place_names(df: pd.DataFrame, config: dict) -> pd.Series:
    """
    Lowercase the titles and remove every place name in the location tree, because many
    compound names contain feature words ("Mountain View", "Lake View", "Garden City").

    Args:
        df (pd.DataFrame): The listings
        config (dict): The configuration dictionary, with the district > area > neighborhood tree
    Returns:
        pd.Series: The cleaned titles
    """
    names = set()
    for district in config["locations"]:
        names.add(district["district"])
        for area in district["areas"]:
            names.add(area["name"])
            names.update(place["name"] for place in area["neighborhoods"])
    names = {name.lower().replace(" compound", "").strip() for name in names}
    # longest first, so "mountain view icity" is removed before "mountain view"
    pattern = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return df["title"].fillna("").str.lower().str.replace(rf"\b(?:{pattern})\b", " ", regex=True)


def extract_finishing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Read the finishing level from the title, keeping the quality tiers that the cleaning
    pipeline merges into "finished". Falls back to the delivery term when the title says nothing.

    Checked from the most specific signal down, so "semi finished super lux" is semi finished.

    Args:
        df (pd.DataFrame): The listings
    Returns:
        pd.DataFrame: The listings with a finishing column
    """
    try:
        title = df["title"].fillna("").str.lower()
        tiers = [
            ("not_finished", r"core\s*&\s*shell|not[\s\-]*finished|unfinished|بدون\s*تشطيب|على\s*الطوب"),
            ("semi_finished", r"semi[\s\-]*finish|نص\s*تشطيب|نصف\s*تشطيب"),
            ("ultra_lux", r"ultra\s*super\s*lux|الترا\s*سوبر\s*لوكس|التر\s*سوبر\s*لوكس"),
            ("super_lux", r"super\s*lux|high\s*lux|سوبر\s*لوكس|سوبرلوكس|هاي\s*لوكس"),
            ("lux", r"\blux\b|\bluxury\s*finish|لوكس|فندقي|فندقى"),
            ("finished", r"finish|متشطب|تشطيب"),
        ]
        df["finishing"] = pd.NA
        for tier, pattern in reversed(tiers):
            # reversed, so the most specific tier is written last and wins
            df.loc[title.str.contains(pattern, regex=True), "finishing"] = tier

        from_title = df["finishing"].notna().sum()
        delivery_term = df["delivery term"].str.replace(" ", "_").replace("core_&_shell", "not_finished")
        df["finishing"] = df["finishing"].fillna(delivery_term).fillna("unknown").astype("string")

        logger.info(f"Read finishing from {from_title} titles: {df['finishing'].value_counts().to_dict()}")
        return df
    except Exception as e:
        logger.error(f"Failed to extract finishing: {e}")
        raise


def extract_view(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Read what the unit overlooks from the title, as one category: nile, golf, lake, pool,
    landscape, other (a view of something else), or none. The rarest and most valuable view wins.

    Args:
        df (pd.DataFrame): The listings
        config (dict): The configuration dictionary, with the location tree
    Returns:
        pd.DataFrame: The listings with a view column
    """
    try:
        title = strip_place_names(df, config)
        views = [
            ("nile", r"\bnile\b|النيل"),
            ("golf", r"\bgolf\b|جولف"),
            ("lake", r"\blakes?\b|\blagoons?\b|\bcrystal\b|بحير|لاجون|كريستال"),
            ("pool", r"\bpools?\s*view|(?:view|overlook\w*|direct(?:ly)?\s*on)\s+(?:\w+\s+){0,2}pools?\b"
                     r"|حمام\s*سباحة|على\s*البول"),
            ("landscape", r"landscape|garden\s*view|park\s*view|\bgreen(?:ery)?\b|لاند\s*سكيب|لاندسكيب|جاردن\s*فيو"),
            ("other", r"\bviews?\b|overlook\w*|فيو|ڤيو|اطلالة|إطلالة|اطلاله"),
        ]
        df["view"] = "none"
        for view, pattern in reversed(views):
            df.loc[title.str.contains(pattern, regex=True), "view"] = view
        df["view"] = df["view"].astype("string")

        logger.info(f"Read views from titles: {df['view'].value_counts().to_dict()}")
        return df
    except Exception as e:
        logger.error(f"Failed to extract view: {e}")
        raise


def extract_title_flags(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Read three yes/no signals from the title:
    - is_corner: a corner unit
    - has_garden: the unit has its own garden (not a garden view). Kept apart from the
      private garden amenity, which sellers tick for any building with a shared garden
    - is_urgent: the seller wants a quick sale or says the price is below the market

    Args:
        df (pd.DataFrame): The listings
        config (dict): The configuration dictionary, with the location tree
    Returns:
        pd.DataFrame: The listings with is_corner, has_garden and is_urgent columns
    """
    try:
        title = strip_place_names(df, config)

        df["is_corner"] = title.str.contains(r"\bcorner\b|ناصي|كورنر", regex=True)

        garden_view = r"garden\s*view|جاردن\s*فيو"
        has_garden = title.str.contains(r"\bgardens?\b|جاردن|حديقة|حديقه|بحديق", regex=True)
        df["has_garden"] = has_garden & ~title.str.contains(garden_view, regex=True)

        urgent = (r"\burgent|quick\s*sale|for\s*fast\s*sale|below\s*(?:the\s*)?market|less\s*than\s*(?:the\s*)?market"
                  r"|عاجل|لسرعة\s*البيع|للسرعة|بيع\s*سريع|أقل\s*من\s*سعر\s*السوق|اقل\s*من\s*سعر\s*السوق|تحت\s*سعر\s*السوق")
        df["is_urgent"] = title.str.contains(urgent, regex=True)

        logger.info(
            f"Flagged {df['is_corner'].sum()} corner units, {df['has_garden'].sum()} with a garden "
            f"and {df['is_urgent'].sum()} urgent sales from titles")
        return df
    except Exception as e:
        logger.error(f"Failed to extract title flags: {e}")
        raise


def flag_compounds(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Flag listings inside a compound or gated city. Only 44% of listings have "Compound" in
    their location name (Sarai, Sodic East, Rehab City don't), so the rule is the other way
    round: a hand-checked list of open neighborhoods in config.yaml, and every other location
    is a compound.

    Args:
        df (pd.DataFrame): The listings, with location
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.DataFrame: The listings with is_compound
    """
    try:
        open_locations = config["features"]["open_locations"]
        df["is_compound"] = ~df["location"].isin(open_locations)
        logger.info(f"Flagged {df['is_compound'].sum()} listings in compounds, "
                    f"{(~df['is_compound']).sum()} outside")
        return df
    except Exception as e:
        logger.error(f"Failed to flag compounds: {e}")
        raise


def drop_reposts(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    # the same unit posted again with the same price and title adds nothing but weight
    try:
        reposts = df["title"].notna() & df.duplicated(config["features"]["unit_key"] + ["price", "title"])
        df = df[~reposts]
        logger.info(f"Dropped {reposts.sum()} exact reposts")
        return df
    except Exception as e:
        logger.error(f"Failed to drop reposts: {e}")
        raise


def add_group_id(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Give near-identical listings the same group_id, so they never end up on both sides of a split.

    Two listings are linked when they describe the same kind of unit (unit_key) and share
    either the price or the title. Links chain: if A shares a price with B and B shares a
    title with C, all three form one group. The groups are the connected components of a
    graph between listings and the (unit, price) and (unit, title) keys they carry.

    Args:
        df (pd.DataFrame): The listings
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.DataFrame: The listings with a group_id column
    """
    try:
        df = df.reset_index(drop=True)
        n_listings = len(df)
        unit_key = config["features"]["unit_key"]

        listing_rows, key_ids, n_keys = [], [], 0
        for column in ["price", "title"]:
            ids = df.groupby(unit_key + [column], dropna=False).ngroup().to_numpy()
            has_value = df[column].notna().to_numpy()
            listing_rows.append(np.flatnonzero(has_value))
            key_ids.append(ids[has_value] + n_keys)
            n_keys += ids.max() + 1
        listing_rows = np.concatenate(listing_rows)
        key_ids = np.concatenate(key_ids)

        # nodes 0..n_listings-1 are listings, the rest are keys
        size = n_listings + n_keys
        graph = coo_matrix((np.ones(len(listing_rows)), (listing_rows, key_ids + n_listings)), shape=(size, size))
        labels = connected_components(graph, directed=False)[1][:n_listings]
        df["group_id"] = pd.factorize(labels)[0]

        logger.info(f"Linked {n_listings} listings into {df['group_id'].nunique()} groups")
        return df
    except Exception as e:
        logger.error(f"Failed to add group ids: {e}")
        raise


def add_split(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Split each segment into train and test (1 of n_folds groups for test), and the train rows
    into n_folds cross-validation folds. A group never crosses a boundary.

    Args:
        df (pd.DataFrame): The listings with a group_id column
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.DataFrame: The listings with a split column ("train"/"test") and a fold column (-1 for test)
    """
    try:
        n_folds = config["features"]["n_folds"]
        seed = config["features"]["random_seed"]
        df = df.reset_index(drop=True)
        df["split"] = "train"
        df["fold"] = -1

        for _, segment in df.groupby(["property_type", "sale_or_rent"]):
            groups = segment["group_id"].to_numpy()
            splitter = GroupKFold(n_folds, shuffle=True, random_state=seed)
            train, test = next(splitter.split(segment, groups=groups))
            df.loc[segment.index[test], "split"] = "test"

            train_index = segment.index[train]
            for fold, (_, valid) in enumerate(splitter.split(train_index, groups=groups[train])):
                df.loc[train_index[valid], "fold"] = fold

        logger.info(f"Split into {(df['split'] == 'train').sum()} train and {(df['split'] == 'test').sum()} test rows")
        return df
    except Exception as e:
        logger.error(f"Failed to split train and test: {e}")
        raise


def flag_price_outliers(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Flag prices per m2 that are implausible for their location, to be excluded when training.

    The comparison is with the location's median price per m2 within the same segment, so
    places that are genuinely expensive keep their listings. Medians come from train rows only,
    falling back to the district and then the whole segment when a location has too few rows.

    Args:
        df (pd.DataFrame): The listings with a split column
        config (dict): The configuration dictionary loaded from config.yaml
    Returns:
        pd.DataFrame: The listings with an is_price_outlier column
    """
    try:
        min_rows = config["features"]["min_location_rows"]
        ratio_limit = config["features"]["outlier_ratio"]
        df["is_price_outlier"] = False

        for _, segment in df.groupby(["property_type", "sale_or_rent"]):
            per_m2 = segment["price"].astype(float) / segment["area (m²)"]
            is_train = segment["split"] == "train"
            typical = pd.Series(np.nan, index=segment.index)
            for level in ["location", "district"]:
                stats = per_m2[is_train].groupby(segment.loc[is_train, level]).agg(["median", "size"])
                medians = stats.loc[stats["size"] >= min_rows, "median"]
                typical = typical.fillna(segment[level].map(medians).astype(float))
            typical = typical.fillna(per_m2[is_train].median())

            ratio = per_m2 / typical
            df.loc[segment.index, "is_price_outlier"] = (ratio > ratio_limit) | (ratio < 1 / ratio_limit)

        logger.info(f"Flagged {df['is_price_outlier'].sum()} price outliers")
        return df
    except Exception as e:
        logger.error(f"Failed to flag price outliers: {e}")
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
            logger.info(
                f"Saved {len(segment)} rows to '{path}' — {segment['group_id'].nunique()} groups, "
                f"{(segment['split'] == 'test').sum()} test, {segment['is_price_outlier'].sum()} price outliers")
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
    df = flag_compounds(df, config)

    df = extract_finishing(df)
    df = extract_view(df, config)
    df = extract_title_flags(df, config)

    df = drop_reposts(df, config)
    df = add_group_id(df, config)
    df = add_split(df, config)
    df = flag_price_outliers(df, config)

    save_segments(df, config)

    logger.info("Feature engineering completed successfully")


if __name__ == "__main__":
    main()
