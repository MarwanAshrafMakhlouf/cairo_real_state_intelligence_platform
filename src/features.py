"""Build one modeling table per segment (property_type x sale_or_rent).

Run from the repo root:  python -m src.features
Writes data/cleaned/segments/<segment>.parquet, each with these extra columns:

    location           most specific known place (neighborhood > area > district)
    group_id           near-identical listings share an id
    split / fold       train/test, and the CV fold (0-4) for train rows (-1 for test)
    is_price_outlier   price per m2 implausible for its location: exclude when training
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

from src.utils import get_logger

logger = get_logger("features")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "cleaned" / "segments"

SIZE = "area (m²)"
SEED = 42
N_FOLDS = 5
MIN_LOCATION_ROWS = 20
OUTLIER_RATIO = 5  # flag prices per m2 more than 5x above or below the location median

# deposit, insurance and price_tier are derived from the price (target leakage)
DROP_COLUMNS = ["deposit", "insurance", "price_tier", "purpose", "seller_name", "city"]

UNIT_KEY = ["property_type", "sale_or_rent", "district", "location", SIZE,
            "bedrooms", "bathrooms", "property_subtype"]

ORDINALS = ["first", "second", "third", "fourth", "fifth",
            "sixth", "seventh", "eighth", "ninth", "tenth"]


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_cleaned(config: dict) -> pd.DataFrame:
    # this config path is relative to notebooks/
    path = ROOT / "notebooks" / config["data_source"]["file_paths"]["cleaned_dataset"]
    return pd.read_parquet(path)


def keep_monthly_rent(df: pd.DataFrame) -> pd.DataFrame:
    """Keep sales and monthly rentals, removing daily rentals mislabelled as monthly."""
    rent = df["sale_or_rent"] == "rent"
    not_monthly = rent & (df["rental frequency"] != "monthly").fillna(True)
    says_daily = df["title"].str.contains(r"\bdaily\b|يومي|باليوم", case=False, regex=True).fillna(False)
    # titles offering "daily and monthly" can carry either price; only low ones are daily
    mislabelled = rent & ~not_monthly & says_daily & (df["price"] < 10_000)
    logger.info(f"Dropped {not_monthly.sum()} non-monthly and {mislabelled.sum()} mislabelled daily rentals")
    return df[~(not_monthly | mislabelled)].drop(columns="rental frequency")


def recover_neighborhood(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Fill missing neighborhoods from titles where the location tree has a finer level."""
    df = df.copy()
    df["area"] = df["area"].str.replace("Lï¿½Avenir", "L'Avenir", regex=False)
    title = df["title"].fillna("").str.lower()
    before = df["neighborhood"].isna()
    found = pd.Series(pd.NA, index=df.index, dtype="string")

    # a known area inside Madinaty (Privado) is already more specific than the phase
    madinaty = (df["district"] == "Madinaty") & df["area"].isna()
    phase = title[madinaty].str.extract(r"\b[bب][\s\-]?(\d{1,2})\b")[0]
    phase = phase.where(pd.to_numeric(phase).between(1, 15))
    found.update("Madinaty B" + phase.dropna())

    rehab = df["area"] == "Rehab City"
    words = "|".join(ORDINALS)
    parts = title[rehab].str.extract(
        rf"phase\s*(\d{{1,2}})\b|\b(\d{{1,2}})(?:st|nd|rd|th)\s+phase|\b({words})\s+phase")
    phase = parts[0].fillna(parts[1]).fillna(
        parts[2].map({word: str(i) for i, word in enumerate(ORDINALS, 1)}))
    phase = phase.where(pd.to_numeric(phase).between(1, 10)).dropna()
    # same names as the location tree ("Third Phase")
    found.update(phase.map(lambda n: f"{ORDINALS[int(n) - 1].title()} Phase").astype("string"))

    for district in config["locations"]:
        for area in district["areas"]:
            mask = (df["district"] == district["district"]) & (df["area"] == area["name"])
            # longest name last so "West Arabella" wins over "Arabella"
            for place in sorted(area["neighborhoods"], key=lambda p: len(p["name"])):
                name = place["name"].lower().replace(" compound", "").strip()
                hit = title[mask].str.contains(rf"\b{name}\b", regex=True)
                found.loc[hit[hit].index] = place["name"]

    df["neighborhood"] = df["neighborhood"].fillna(found)
    logger.info(f"Recovered {(before & df['neighborhood'].notna()).sum()} neighborhoods from titles")
    return df


def add_location(df: pd.DataFrame) -> pd.DataFrame:
    """For many places the area itself is the compound, so a null neighborhood isn't missing."""
    df = df.copy()
    df["location"] = df["neighborhood"].fillna(df["area"]).fillna(df["district"])
    return df


def drop_reposts(df: pd.DataFrame) -> pd.DataFrame:
    reposts = df["title"].notna() & df.duplicated(UNIT_KEY + ["price", "title"])
    logger.info(f"Dropped {reposts.sum()} exact reposts")
    return df[~reposts]


def add_group_id(df: pd.DataFrame) -> pd.DataFrame:
    """Link listings of the same kind of unit that share a price or a title."""
    n = len(df)
    rows, groups, offset = [], [], 0
    for column in ["price", "title"]:
        ids = df.groupby(UNIT_KEY + [column], dropna=False).ngroup().to_numpy()
        valid = df[column].notna().to_numpy()
        rows.append(np.flatnonzero(valid))
        groups.append(ids[valid] + offset)
        offset += ids.max() + 1
    rows, groups = np.concatenate(rows), np.concatenate(groups)
    # bipartite graph listing <-> key: connected listings form one group
    graph = coo_matrix((np.ones(len(rows)), (rows, groups + n)), shape=(n + offset, n + offset))
    labels = connected_components(graph, directed=False)[1][:n]
    return df.assign(group_id=pd.factorize(labels)[0])


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """20% test and 5 CV folds over the rest; a group never crosses a boundary."""
    df = df.reset_index(drop=True)
    train, test = next(GroupKFold(5, shuffle=True, random_state=SEED).split(df, groups=df["group_id"]))
    split = np.full(len(df), "train", dtype=object)
    split[test] = "test"
    fold = np.full(len(df), -1)
    folds = GroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for i, (_, valid) in enumerate(folds.split(train, groups=df["group_id"].to_numpy()[train])):
        fold[train[valid]] = i
    return df.assign(split=split, fold=fold)


def flag_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Compare with the location's typical price per m2, using medians from train rows only.

    Location-relative so that genuinely expensive places (Nile hotel units) survive.
    """
    per_m2 = df["price"].astype(float) / df[SIZE]
    train = df["split"] == "train"
    typical = pd.Series(np.nan, index=df.index)
    for level in ["location", "district"]:
        stats = per_m2[train].groupby(df.loc[train, level]).agg(["median", "size"])
        medians = stats.loc[stats["size"] >= MIN_LOCATION_ROWS, "median"]
        typical = typical.fillna(df[level].map(medians).astype(float))
    typical = typical.fillna(per_m2[train].median())
    ratio = per_m2 / typical
    return df.assign(is_price_outlier=(ratio > OUTLIER_RATIO) | (ratio < 1 / OUTLIER_RATIO))


def main() -> None:
    config = load_config()
    df = load_cleaned(config)
    logger.info(f"Loaded {len(df)} listings")
    df = df.drop(columns=DROP_COLUMNS)
    df = keep_monthly_rent(df)
    df = recover_neighborhood(df, config)
    df = add_location(df)
    df = drop_reposts(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for (property_type, transaction), segment in df.groupby(["property_type", "sale_or_rent"]):
        segment = flag_price_outliers(add_split(add_group_id(segment)))
        segment = segment.drop(columns=["property_type", "sale_or_rent"])
        # level_clean mixes numbers and words
        segment["level_clean"] = segment["level_clean"].astype("string")
        name = f"{property_type}_{transaction}"
        segment.to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)
        logger.info(
            f"{name}: {len(segment)} rows, {segment['group_id'].nunique()} groups, "
            f"{(segment['split'] == 'test').sum()} test, {segment['is_price_outlier'].sum()} price outliers")


if __name__ == "__main__":
    main()
