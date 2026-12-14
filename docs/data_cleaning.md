# Data Cleaning Pipeline Architecture

**Author:** Marwan Ashraf
**Last updated:** December 2026
**Dataset:** ~76,000 property listings scraped from a major Egyptian real estate platform (2024-04-29 to 2026-05-04)

## Overview

`src/cleaning.py` turns the raw scraped CSV into a clean, properly typed Parquet file ready for EDA and modeling. It is the script version of `notebooks/data_cleaner.ipynb`, which holds the full investigation, KDE plots and reasoning behind each step.

The pipeline is sequential: each function takes the DataFrame, applies one transformation and returns it. Every step is wrapped in `try/except`, logs its result through `get_logger` from `src/utils.py`, and re-raises on failure.

Listing titles mix Arabic and English, often within the same title, so every extraction from titles (floor level, finishing) has a separate path for each language.

## Architecture Diagram

```mermaid
flowchart TD
    A[(raw listings CSV)] --> B[Load]
    B --> C[Drop irrelevant columns]
    C --> D["Fix types<br/>bool, date, price, area, strings"]
    D --> E[Drop rows without a price]
    E --> F["Floor level<br/>-> level_clean"]
    F --> G["Finishing<br/>-> delivery term"]
    G --> H["Rental frequency<br/>nulls -> monthly"]
    H --> I[Clean deposit and insurance]
    I --> J["Delivery date<br/>-> is_off_plan"]
    J --> K[Clean bedrooms and bathrooms]
    K --> L[(cleaned dataset parquet)]
```

## Components

### Stage 0: Load

`load_data()` reads the raw CSV from the `raw_file` path.

### Stage 1: Drop irrelevant columns

`drop_irrelevant_columns()` drops these columns unconditionally:

| Column | Reason |
|---|---|
| `compound` | 3 non-null values, redundant with `neighborhood` |
| `area (mÂ²)` | Encoding artifact of `area (m²)`, a duplicate |
| `monthly installments` | Out of modeling scope |
| `payment period (years)` | Out of modeling scope |
| `price type` | Redundant with `sale_or_rent` |

### Stage 2: Fix data types

| Function | What it does |
|---|---|
| `fix_boolean_features()` | Casts every amenity column in `features_list` (e.g. `private garden`, `pool`, `security`) to `bool` |
| `fix_listing_date()` | Parses `listing_date` to a datetime; unparseable values become `NaT` |
| `fix_price()` | Strips thousand separators and the `EGP` prefix, turns the string `"nan"` into a null, casts to nullable `Int64` |
| `fix_delivery_date()` | Casts `delivery date` to string as-is; its values are too inconsistent to parse, and `derive_off_plan()` uses them later |
| `fix_area()` | Strips thousand separators from `area (m²)` and converts it to a number, keeping decimals such as 163.5 |
| `fix_object_dtypes()` | Lets pandas pick a nullable type for every remaining text column |

### Stage 3: Drop missing prices

`drop_missing_prices()` drops every row without a price. Investigation confirmed these rows had nothing recoverable in any other column: no district, no property type.

### Stage 4: Floor level imputation

The raw `level` column started with ~6k filled values out of 76k. `build_level_clean()` fills it in layers and normalizes the result into `level_clean`, reaching 50k+ filled values:

1. **Subtype logic**: `impute_level()` fills rows from the property type and subtype
2. **English titles**: `extract_floor_info()` runs 9 English regex patterns on titles containing "floor" (ordinals like "2nd floor", words like "second floor", hints like "ground floor" or "roof floor", and forms like "two-floor")
3. **Edge case**: listing 32481 is set to ground, the one title where "level" refers to the floor rather than finishing quality
4. **Garden in title**: listings mentioning "with garden" get `private garden = True` and the subtype logic again
5. **Standardization**: `standardize_level()` maps the results to a controlled vocabulary
6. **Arabic titles**: `extract_arabic_floor_info()` searches titles for phrases built on دور (floor), الدور and بالدور, and `standardize_arabic_level()` maps them

The original `level` and the intermediate `imputed_level` columns are dropped at the end.

Subtype rules in `impute_level()`:

| property_type | property_subtype | Imputed value |
|---|---|---|
| `apartments` | `Penthouse` | top floor |
| `apartments` | `Roof` | roof |
| `villas` | any | Independent Unit |

Vocabulary in `standardize_level()`:

| Input keywords | Output |
|---|---|
| `ground`, `garden floor` | ground |
| `roof`, `top`, `last`, `highest`, `high` | top |
| `recurring`, `repeated`, `repetitive`, `typical`, `full` | recurring |
| `basement` | basement |
| `hdf` | null (refers to the apartment size, not the floor) |
| Ordinal or number words (`first`, `two`, ...) | Integer (1, 2, ...) |
| Numeric string | Integer, or top if above 50 |
| Anything else | Kept as written |

`standardize_arabic_level()` maps متكرر to recurring, ground floor variants (الأرضي, ارضي) to ground, and common colloquial ordinals (دور أول -> 1, دور تاني -> 2, دور تالت -> 3, and so on) to integers. Unmatched phrases become null.

### Stage 5: Finishing (delivery term) imputation

`impute_delivery_term()` fills null `delivery term` values from the title in three passes:

1. **English, core & shell**: titles containing "core & shell"
2. **English, finished**: titles containing "finished" become semi finished, not finished or finished
3. **Arabic, تشطيب**: Arabic titles containing تشطيب are classified by `classify_finishing()`

`classify_finishing()` returns one of:

| Output | Meaning |
|---|---|
| `not_finished` | بدون تشطيب |
| `semi_finished` | نص / نصف تشطيب, semi-finished |
| `finished` | Any quality tier: ultra super lux, high lux, super lux, hotel, lux, or plain تشطيب |
| `unknown` | No recognizable finishing signal |

Patterns are checked in that order, so the most specific match wins.

Even after imputation, `delivery term` remains ~71% missing. It is kept for EDA and the chatbot, and excluded from the model.

### Stage 6: Rental frequency imputation

`impute_rental_frequency()` fills null `rental frequency` with monthly for rental listings.

### Stage 7: Deposit and insurance

`fix_deposit_insurance()` strips thousand separators from `deposit` and `insurance` and casts them to `Int64`. It runs after the rental frequency step because both are rental fields.

### Stage 8: Off-plan flag

`derive_off_plan()` creates `is_off_plan`, true when `delivery date` is a year from 2027 to 2030, and drops `delivery date`. A delivery year after the current year (2026) means the unit is not built yet. Garbage values in the raw column ("soon", "within 6 months", 7, 13) map to false.

### Stage 9: Bedrooms and bathrooms

`clean_room_columns()` applies `clean_room_column()` to `bedrooms` and `bathrooms`: "10+" becomes 10, "3" and "3.0" collapse to the same number, values are clipped to 1 to 10, and the result is a nullable `Int64`.

### Stage 10: Save

`save_cleaned_data()` writes the result to Parquet at the `cleaned_dataset` path. Parquet keeps the nullable integers, booleans and dates without type drift on reload, which CSV would lose.

## Data Flow

The scraper's raw CSV goes in, the cleaned Parquet comes out, in the order shown in the diagram. `main()` calls the stages in that order. The cleaned Parquet is then read by the EDA notebook, which adds `price_tier`, and by `src/features.py`, which builds the modeling tables. The app reads a copy uploaded to Hugging Face.

## Configuration

`main()` opens `../config.yaml`, one directory above the working directory. The keys it uses:

| Key | Used for |
|---|---|
| `data_source.file_paths.raw_file` | Input raw CSV |
| `data_source.file_paths.cleaned_dataset` | Output Parquet |
| `data_source.real_estate_website.features_list` | Amenity columns cast to `bool` |

## Running

`cleaning.py` defines `main()` but never calls it, and it opens `../config.yaml`. It has to be run from a direct subdirectory of the repository root, with the root on `PYTHONPATH`, by calling `main()` from `src.cleaning`.

## Known Issues

- **Python version.** The helper functions use `str | None` type hints, which need Python 3.10 or later. The project is pinned to 3.9, where importing `cleaning.py` fails.
- **`price_tier` is overwritten.** `price_tier` is added in the EDA notebook, not here, but this script writes to the same `cleaned_dataset` path. Rerunning it replaces the file with a version without `price_tier`, which the app's Overview page needs.

## Cleaning Decisions Summary

| Column | Action | Reason |
|---|---|---|
| `compound` | Dropped | 3 non-null values |
| `price type` | Dropped | Redundant |
| `area (mÂ²)` | Dropped | Encoding artifact duplicate |
| `monthly installments` | Dropped | Out of scope |
| `payment period (years)` | Dropped | Out of scope |
| `price` | Cleaned -> `Int64` | Strip currency formatting |
| `listing_date` | Parsed -> datetime | Enable date analysis |
| `area (m²)` | Cleaned -> `float` | Strip thousand separators |
| `level` | Imputed (layers) -> `level_clean` | 6k -> 50k+ coverage |
| `delivery date` | Derived `is_off_plan` -> dropped | ~75k nulls; a future year is the only signal |
| `delivery term` | Partially imputed from titles | 71% missing; EDA and chatbot only |
| `rental frequency` | Nulls -> monthly | KDE confirmed price alignment with monthly |
| `deposit` / `insurance` | Cleaned -> `Int64` | Strip thousand separators |
| `bedrooms` / `bathrooms` | Normalized -> `Int64` | Collapse float/int/string variants, cap at 10 |

## Findings and Notes

These are the key findings from the cleaning work. For the full analysis, KDE plots and deeper investigation, see `notebooks/data_cleaner.ipynb`.

**Level imputation:** Most of the ~44k listings with no level info simply didn't include it in the listing. This is common for ground-floor apartments and mid-rise buildings in informal areas, and is not a scraping gap. The `private garden` flag turned out to be building-level information, not unit-level: advertisers apply it to any apartment with access to a shared garden or even a small landscape in front of the building.

**Delivery term:** Even after imputing ~13k values from titles, the column is still 71% missing. The missingness is not random: sellers of ready units rarely mention finishing in the title, so the missing values are likely finished units. It is kept for EDA and the chatbot but excluded from the model.

**Rental frequency:** 2,430 rental listings had no frequency. KDE analysis confirmed their price distribution is nearly identical to monthly rentals. Daily rentals are a separate, clearly distinct segment (peaked at 2k-5k EGP vs ~50k median for monthly) and account for only 283 listings out of 14k rentals. Imputing unknowns as monthly is well justified.

**Deposit and insurance:** Only ~21% of rental listings have these fields filled. They are concentrated in New Cairo (948 listings) and Madinaty (938 listings), together 63% of all deposit and insurance records. This reflects a compound rental norm in those areas, not a city-wide standard. Both are derived from the price, so they are kept out of the model and retained for the chatbot, which can use them to advise landlords listing in those districts.

**Off-plan:** The `delivery date` column had ~75k nulls and inconsistent garbage values. The only meaningful signal was whether the delivery year is in the future, which became the `is_off_plan` flag. Off-plan properties price differently from ready units, so this flag should be a significant feature in modeling.

**Bilingual data:** The dataset mixes Arabic and English, often within the same title. Egyptian listings also use heavily colloquial Arabic (دور تالت instead of الدور الثالث, نص instead of نصف). Every regex-based extraction had to handle both languages and informal spellings separately.

**New Cairo dominance:** New Cairo appears disproportionately across almost every segment: rental frequency unknowns, deposit and insurance records, level data gaps. Any model trained on this dataset should be evaluated per district where possible, so New Cairo doesn't skew the overall metrics.

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Orchestration | `src/cleaning.py` | `main()` |
| Load and save | `src/cleaning.py` | `load_data()`, `save_cleaned_data()` |
| Column drops | `src/cleaning.py` | `drop_irrelevant_columns()`, `drop_missing_prices()` |
| Type fixes | `src/cleaning.py` | `fix_boolean_features()`, `fix_listing_date()`, `fix_price()`, `fix_delivery_date()`, `fix_area()`, `fix_object_dtypes()`, `fix_deposit_insurance()` |
| Floor level | `src/cleaning.py` | `build_level_clean()`, `impute_level()`, `extract_floor_info()`, `extract_arabic_floor_info()`, `standardize_level()`, `standardize_arabic_level()` |
| Finishing | `src/cleaning.py` | `impute_delivery_term()`, `classify_finishing()` |
| Rental frequency | `src/cleaning.py` | `impute_rental_frequency()` |
| Off-plan | `src/cleaning.py` | `derive_off_plan()` |
| Rooms | `src/cleaning.py` | `clean_room_columns()`, `clean_room_column()` |
| Investigation | `notebooks/data_cleaner.ipynb` | |
| Logger | `src/utils.py` | `get_logger()` |

## Glossary

| Term | Definition |
|---|---|
| `level_clean` | Standardized floor level: an integer floor, or ground, top, recurring, basement |
| Recurring floor | A typical middle floor, from the Arabic متكرر |
| Delivery term | The finishing level of the unit (not finished, semi finished, finished, core & shell) |
| Off-plan | A unit sold before it is built, with delivery in a later year |
| Segment | One of the four combinations of property type (apartments, villas) and sale or rent |
| Compound | A gated residential development; often what `area` names when `neighborhood` is null |
