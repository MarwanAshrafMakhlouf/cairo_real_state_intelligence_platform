# Overprice Detector Architecture

**Author:** Marwan Ashraf
**Last updated:** December 2026

## Overview

The overprice detector tells whether a listing's asking price is above what similar listings ask. It is not a separate model: it uses each segment's price model (see [price_models.md](price_models.md)) to predict a price, puts a range around that prediction, and flags listings whose asking price is above the range.

Two rules keep it honest:

1. **A listing is never judged by a model that trained on it.** A model would have partly memorized that listing's own price and look more confident than it is.
2. **The range is measured, not assumed.** Its width comes from how far asking prices actually fall from out-of-fold predictions, and the test listings confirm that it covers about 80% of listings.

Prices are asking prices, not sale prices, so the result is worded as "above similar listings", not "overpriced".

## Architecture Diagram

```mermaid
flowchart TD
    A[(segment tables)] --> B["cross_validate()<br/>out-of-fold prediction<br/>for every train listing"]
    M[(saved segment model)] --> B
    B --> C["fit_range()<br/>10th and 90th percentile<br/>of asking / predicted"]
    C --> D[(segment_range.json)]
    C --> E["check on test listings<br/>coverage ~80%"]
    B --> F[(segment_oof.parquet)]
    F --> G["score_segment()"]
    M -->|test listings<br/>and price outliers| G
    D --> G
    G --> H[(scored_listings.parquet<br/>all 4 segments)]
    H --> U["upload.py"]
    M --> U
    D --> U
    U --> HF[(Hugging Face<br/>models/)]
    HF --> P["estimator page<br/>estimate + asking price check"]
```

## Components

### Price range

**Location**: `src/price_range.py`

**Key Functions**:
- `fit_range()` - Predicts every train listing out-of-fold with the segment's chosen model and parameters, and takes the 10th and 90th percentiles of asking price / predicted price as the range's low and high ratios. Checks the coverage on the test listings and saves the out-of-fold predictions for scoring
- `predict_range()` - For any listings, the predicted price and the range: predicted × low ratio to predicted × high ratio
- `predict_district_range()` - For a unit anywhere in a district, when no compound or neighborhood is given:
  - The unit is priced in every location of the district.
  - Around each prediction, asking prices spread log-normally, with the range ratios as their 10th and 90th percentiles.
  - These spreads are mixed, each location weighted by its listing count, and the mixture's 10th, 50th and 90th percentiles become the low, predicted and high prices.

  For a single location it gives back `predict_range()`'s range. For a district, the range also covers the gap between its cheap and expensive places. For a 150 m² apartment for sale in New Cairo, that is 4.7M to 12.9M, against 17.3M to 27.1M in Mivida alone

The range is a ratio of the prediction, so it scales with the price: a listing predicted at 10 million gets a range of about 8.1 to 12.6 million.

### Scoring

**Location**: `src/overprice.py`

**Key Functions**:
- `score_segment()` - Gives every listing a predicted price and range from a model that never trained on it, then flags it:
  - Train listings use their out-of-fold prediction
  - Test listings use the final model, which trained only on train listings
  - Price outliers, left out of training, also use the final model
- `save_scored()` - Writes all four segments to one file for the app

Columns added to each listing:

| Column | Meaning |
|---|---|
| `predicted` | The price similar listings suggest |
| `low`, `high` | The range where about 80% of similar listings are priced |
| `price_vs_predicted` | How far the asking price is from the prediction, in percent |
| `above_range` | The asking price is above the range: above similar listings |
| `below_range` | The asking price is below the range |

### Upload

**Location**: `src/upload.py`

**Key Functions**:
- `list_model_files()` - Collects each segment's model, range and typical listing, and the scored listings, failing if any is missing
- `upload_files()` - Uploads them in one commit to the `models/` folder of the Hugging Face dataset repository the app reads from. The token is `HF_WRITE_TOKEN` in `.streamlit/secrets.toml`, separate from the read-only token the app uses

### Estimator page

**Location**: `src/app/pages/estimator.py`, with `load_price_model()` and `load_scored_listings()` in `src/app/data_loader.py`

The page opens with a short explanation and two buttons, and predicts nothing until the user asks:
- **Estimate a price**: for someone selling or renting out a unit, who wants to know what to ask
- **Check a price**: for someone who saw a listing or got an offer. They also enter the price, and the result leads with the verdict

The inputs appear once a mode is chosen. Results show only after the mode's button is pressed. If a detail changes afterwards, the page asks for the button again instead of showing a result for the old details. The mode is set in a button callback, so the details entered stay when switching between the two.

- **Inputs**: district, and optionally a compound or neighborhood, chosen from the scored listings so the model has seen them. "All of {district}" is the default, for listings that only give a district or a district-wide check; size, bedrooms and bathrooms, starting at the location's median; subtype and finishing; and the other inputs under "More details", starting at the segment's typical listing
- **Estimate**: the predicted price, its range, and the price per m²
- **Price check**: a price above the range is "above similar listings", below it "below similar listings", otherwise "in line"
- **Charts**: the asking price per m² of listings in the same location and of a similar size (within 30%, when there are at least 10), with the range and the estimate marked; and the inputs that move the estimate most, from `explain_listing()` in `src/explain.py`
- **Whole district**: with no compound chosen, the estimate comes from `predict_district_range()`. The drivers chart leaves out location, which is averaged, and is explained on the district's most listed place. Key Insights add the cheapest and most expensive places (with at least 10 listings) for the same unit
- **Key Insights**: the range, the estimate against the location's median, the strongest drivers, and the share of the location's listings above similar listings

The model files carry their own column lists, so the app needs no `config.yaml`.

## Data Flow

1. `train.py` saves each segment's model with its chosen candidate and parameters.
2. `price_range.py` refits that candidate on each set of four folds to predict the fifth, measures the range, checks it on test, and saves the range and the out-of-fold predictions.
3. `overprice.py` combines the out-of-fold predictions with final-model predictions for the test listings and price outliers, flags each listing, and writes `scored_listings.parquet`.
4. `upload.py` sends the models, ranges, typical listings and scored listings to Hugging Face.
5. The estimator page downloads them once (cached), predicts the user's unit with `predict_range()` (or `predict_district_range()` for a whole district), and compares the asking price with the range.

## Results

### Ranges

| Segment | Range around the prediction | Inside the range (test) | Above the range (test) |
|---|---|---|---|
| Apartments for sale | 0.81× to 1.26× | 81.6% | 9.6% |
| Villas for sale | 0.76× to 1.34× | 81.9% | 8.5% |
| Apartments for rent | 0.77× to 1.31× | 79.3% | 10.7% |
| Villas for rent | 0.75× to 1.39× | 83.9% | 9.1% |

The test listings were seen by neither the models nor the ratios, so the close match with the 80% target shows the ranges are well calibrated. The ranges are wider where the models are less accurate, villas and rentals.

### Scored listings

All 71,237 listings are scored. About 10% of each segment is above the range by construction: the range is set so that a tenth of listings fall above it.

| Segment | Listings | Above similar listings | Below |
|---|---|---|---|
| Apartments for sale | 37,695 | 3,761 (10.0%) | 3,694 |
| Villas for sale | 17,381 | 1,690 (9.7%) | 1,735 |
| Apartments for rent | 13,492 | 1,368 (10.1%) | 1,396 |
| Villas for rent | 2,669 | 262 (9.8%) | 262 |

Listings flagged `is_urgent` (a quick sale or "below market" in the title) are less often above the range (7.2% against 10%), which fits what their titles claim.

## Limitations

- **One range width per segment.** The range has the same relative width everywhere in a segment. Where the model is less accurate, more listings fall outside it: Maadi has 24% of apartment rentals above the range and 20% of apartment sales, and Nasr City 19% of apartment sales, about twice the average. In those districts a flag means less, and a district-specific width would be fairer.
- **Asking prices.** The data has no sale prices, so the detector compares a listing with other asking prices. A whole market asking too much would not show.
- **What the model can't see.** The view from a specific unit, its condition, or a better building within a compound are not in the data. A listing above the range may be justified by them.

## Configuration

| Key | Used for |
|---|---|
| `models.range_quantiles` | The percentiles that set the range (default 0.1 and 0.9, an 80% range) |
| `models.scored_listings` | Where the scored listings are written |
| `models.models_directory` | Where the models, ranges (`<segment>_range.json`) are read and written |
| `models.results_directory` | Where the out-of-fold predictions (`<segment>_oof.parquet`) are kept |

## Running

From the repository root, after training the four models:
1. `uv run python -m src.price_range` (refits each model five times, a few minutes)
2. `uv run python -m src.overprice`
3. `uv run python -m src.upload` (needs a write token). If the upload stalls, set `HF_HUB_DISABLE_XET=1` to send the files over plain LFS

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Range | `src/price_range.py` | `fit_range()`, `predict_range()`, `predict_district_range()` |
| Scoring | `src/overprice.py` | `score_segment()`, `save_scored()`, `main()` |
| Out-of-fold predictions | `src/evaluation.py` | `cross_validate()` |
| Model refits | `src/train.py` | `fit_predict()`, `exclude_columns()` |
| Upload | `src/upload.py` | `list_model_files()`, `upload_files()` |
| App loading | `src/app/data_loader.py` | `load_price_model()`, `load_scored_listings()` |
| Estimator page | `src/app/pages/estimator.py` | `category_options()`, `format_price()` |

## Glossary

| Term | Definition |
|---|---|
| Above similar listings | Asking price above the range; the detector's flag |
| Price range | Predicted price × low ratio to predicted price × high ratio |
| Out-of-fold prediction | A prediction from a model fitted on the other folds, which never saw the listing |
| Coverage | The share of test listings whose asking price falls inside the range |
| Price outlier | A price per m² implausible for its location, left out of training but still scored |
