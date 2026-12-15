# Feature Engineering Architecture

**Author:** Marwan Ashraf
**Last updated:** December 2026

## Overview

`src/features.py` turns the cleaned dataset into four modeling tables, one per segment: apartments for sale, apartments for rent, villas for sale and villas for rent. The segments have very different price scales, so each gets its own table and, later, its own price model.

On the way it removes what would mislead a model (price-derived columns, rentals not priced per month, reposted listings), adds location and title features, and splits each segment into train and test so that near-identical listings never sit on both sides. Features are left unencoded: categorical columns such as `location` are encoded inside cross-validation, so the encoding never sees the rows it is scored on.

`notebooks/feature_engineering.ipynb` is the earlier exploration. Its splits in `data/cleaned/to_be_processed/` are random, so copies of the same listing cross train and test; models are trained on the tables described here instead.

## Architecture Diagram

```mermaid
flowchart TD
    A[(cleaned dataset<br/>parquet)] --> B[Drop price-derived<br/>and unused columns]
    B --> C[Keep sales and<br/>monthly rentals]
    C --> D["Recover neighborhoods<br/>compounds, then phases"]
    D --> E[location column]
    E --> L["Flag compounds<br/>is_compound"]
    L --> F["Title features<br/>finishing, view, corner,<br/>garden, urgent"]
    F --> G[Drop exact reposts]
    G --> H[Group near-identical<br/>listings]
    H --> I["Split per segment<br/>train/test + 5 folds"]
    I --> J[Flag price outliers]
    J --> K[(4 segment tables<br/>data/cleaned/segments/)]
```

## Components

### Column drops

**Function**: `drop_unused_columns()`

`deposit`, `insurance` and `price_tier` are computed from the price, so giving them to a model would leak the answer. `purpose`, `seller_name` and `city` carry no useful signal. All six come from the `leakage_columns` and `unused_columns` config lists.

### Rental frequency

**Function**: `keep_monthly_rent()`

Rent prices mix daily, weekly, monthly and yearly listings, which are not comparable. Monthly rentals are 98% of the rent listings, so only they are kept: 359 non-monthly rentals are dropped. A further 19 listings are labelled monthly but are daily rentals: their title offers the unit daily and the price is below `max_daily_price` (10,000 EGP). Titles offering "daily and monthly" can carry either price, which is why the price check is needed. The `rental frequency` column is then dropped, since every remaining rental is monthly.

### Neighborhood recovery

**Functions**: `recover_compounds()`, `recover_phases()`

About half the listings have no neighborhood. Two passes fill some of them from the title:

1. **Compounds** (236 recovered): the compound names that the location tree in `config.yaml` lists under the listing's own district and area are searched for in the title. Names are matched shortest first, so a longer name such as "West Arabella" overwrites "Arabella".
2. **Phases** (2,874 recovered): Madinaty phases written as B1 to B15 (or ب1) become "Madinaty B1" and so on, but only where the area is unknown, as a known area like Privado is already more specific. Rehab City phases written as "phase 3", "3rd phase" or "third phase" become "Third Phase", the naming the location tree uses.

A null neighborhood usually means the area is already the compound, so `main()` adds a `location` column: the neighborhood if known, otherwise the area, otherwise the district.

### Compound flag

**Function**: `flag_compounds()`

`is_compound` marks listings inside a compound or a gated city. It lets analyses and the chatbot split an area's prices: 5th Settlement apartment rents have a median of 70K a month inside compounds against 25K outside.

Only 44% of listings have "Compound" in their location name. Sarai, Sodic East, Mountain View 1.1 and Rehab City don't. So the rule works the other way round: a hand-checked list of open locations in `config.yaml`, and every other location is a compound. The list was built from all 372 location names without "Compound" and covers:
- old Cairo districts, such as Zamalek, Shubra and Downtown;
- New Cairo's open neighborhoods, such as Narges, Lotus, Banafseg, Yasmeen, Andalous and the Investors areas;
- New Capital's R-districts, Maadi's streets, and Nasr City's districts and streets.

Rehab City and Madinaty (with its B-phases and Privado) count as compounds: they are gated cities, and their prices behave like compounds'. 87% of listings end up in compounds, 98% of villas. The flag is not a model input: the target-encoded `location` already carries it.

### Title features

**Functions**: `extract_finishing()`, `extract_view()`, `extract_title_flags()`, helper `strip_place_names()`

Titles mix Arabic and English, so every pattern has both. Many compound names contain feature words ("Mountain View", "Lake View", "Garden City"), so `strip_place_names()` removes every place name in the location tree from the title before views and flags are read.

| Column | Values | How it is read |
|---|---|---|
| `finishing` | not_finished, semi_finished, finished, lux, super_lux, ultra_lux, unknown | Finishing words in the title, most specific tier first, so "semi finished super lux" is semi finished. Falls back to `delivery term` when the title says nothing. Unlike `delivery term`, it keeps the quality tiers |
| `view` | nile, golf, lake, pool, landscape, other, none | What the unit overlooks. The rarest, most valuable view wins when a title names several |
| `is_corner` | bool | "corner", ناصية, كورنر |
| `has_garden` | bool | The unit has its own garden: "garden", جاردن, حديقة, but not "garden view". Kept apart from the `private garden` amenity, which sellers tick for any building with a shared garden |
| `is_urgent` | bool | A quick sale or a price below the market: "urgent", "quick sale", "below market", عاجل, لسرعة البيع. The generic "لقطة" (bargain) is not counted, as it appears in ordinary listings too |

None of these features read the price written in some titles.

### Reposts and groups

**Functions**: `drop_reposts()`, `add_group_id()`

Many listings are the same unit posted more than once. Exact reposts, with the same unit, price and title, are dropped (3,164 rows).

The remaining near-duplicates are kept but grouped. Two listings are linked when they describe the same kind of unit (the `unit_key` columns: segment, district, location, size, bedrooms, bathrooms, subtype) and share either the price or the title. Links chain: if A shares a price with B, and B shares a title with C, all three form one group. Technically, the groups are the connected components of a graph between listings and the keys they carry.

### Train/test split

**Function**: `add_split()`

Within each segment, `GroupKFold` puts one fifth of the groups in test and divides the rest into 5 cross-validation folds. A group is never split, so a model is never scored on a copy of a listing it trained on. The `split` column holds train or test, and `fold` holds the fold number (0 to 4) for train rows and -1 for test rows.

### Price outliers

**Function**: `flag_price_outliers()`

A listing is flagged when its price per m² is more than 5 times above or below the typical price per m² of its location in the same segment. Typical prices are medians from train rows only, so the test set doesn't influence them. A location with fewer than 20 train rows falls back to its district, and then to the whole segment. Comparing with the location, not the whole market, keeps listings in genuinely expensive places. 131 listings are flagged; they are to be excluded from training, not deleted.

## Data Flow

1. `main()` loads `config.yaml` and reads the cleaned dataset from `input_dataset`.
2. The steps run in the order of the diagram on the full dataset. Splitting and outlier flagging work segment by segment internally.
3. `save_segments()` writes one parquet per segment to `segments_directory`, without the `property_type` and `sale_or_rent` columns, which are constant within a segment.

| Segment | Rows | Groups | Test rows | Price outliers |
|---|---|---|---|---|
| apartments_sale | 37,695 | 27,565 | 7,490 | 47 |
| apartments_rent | 13,492 | 8,382 | 2,900 | 56 |
| villas_sale | 17,381 | 14,009 | 3,446 | 15 |
| villas_rent | 2,669 | 2,131 | 531 | 13 |

## Configuration

All settings are in the `features` section of `config.yaml` at the repository root, which is not in git. Its paths are root-relative.

| Key | Used for |
|---|---|
| `features.input_dataset` | The cleaned dataset |
| `features.segments_directory` | Where the four tables are written |
| `features.leakage_columns` | Price-derived columns to drop |
| `features.unused_columns` | Other columns to drop |
| `features.max_daily_price` | Highest price at which a "monthly" rental offered daily counts as daily |
| `features.unit_key` | Columns that describe the same kind of unit, for reposts and groups |
| `features.random_seed` | Seed for the split |
| `features.n_folds` | Number of cross-validation folds (also sets the test share, 1 in 5 groups) |
| `features.min_location_rows` | Train rows a location needs for its own median price per m² |
| `features.outlier_ratio` | How many times above or below the typical price per m² counts as an outlier |
| `features.open_locations` | Locations outside compounds; every other location is a compound or gated city |
| `locations` | The district > area > neighborhood tree, for neighborhood recovery and place-name stripping |

## Running

From the repository root: `uv run python -m src.features`. It logs each step's counts to `logs/features.log`.

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Orchestration | `src/features.py` | `main()`, `load_data()`, `save_segments()` |
| Column drops | `src/features.py` | `drop_unused_columns()` |
| Rental frequency | `src/features.py` | `keep_monthly_rent()` |
| Neighborhoods | `src/features.py` | `recover_compounds()`, `recover_phases()` |
| Compound flag | `src/features.py` | `flag_compounds()` |
| Title features | `src/features.py` | `strip_place_names()`, `extract_finishing()`, `extract_view()`, `extract_title_flags()` |
| Groups and split | `src/features.py` | `drop_reposts()`, `add_group_id()`, `add_split()` |
| Outliers | `src/features.py` | `flag_price_outliers()` |
| Earlier exploration | `notebooks/feature_engineering.ipynb` | |
| Logger | `src/utils.py` | `get_logger()` |

## Glossary

| Term | Definition |
|---|---|
| Segment | One of the four combinations of property type (apartments, villas) and sale or rent |
| Leakage | A model input computed from the price, which makes the model look better than it is |
| `location` | The most specific known place of a listing: neighborhood, else area, else district |
| Compound | A gated development, including the gated cities Rehab City and Madinaty; `is_compound` |
| Repost | The same unit posted again with the same price and title |
| Group | Listings linked as the same unit; a group is never split between train and test |
| Fold | One of the 5 parts of the train rows used for cross-validation |
| Price outlier | A price per m² implausible for its location, excluded when training |
