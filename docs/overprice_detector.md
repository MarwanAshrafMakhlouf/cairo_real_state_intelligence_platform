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
```

## Components

### Price range

**Location**: `src/price_range.py`

**Key Functions**:
- `fit_range()` - Predicts every train listing out-of-fold with the segment's chosen model and parameters, and takes the 10th and 90th percentiles of asking price / predicted price as the range's low and high ratios. Checks the coverage on the test listings and saves the out-of-fold predictions for scoring
- `predict_range()` - For any listings, the predicted price and the range: predicted × low ratio to predicted × high ratio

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

## Data Flow

1. `train.py` saves each segment's model with its chosen candidate and parameters.
2. `price_range.py` refits that candidate on each set of four folds to predict the fifth, measures the range, checks it on test, and saves the range and the out-of-fold predictions.
3. `overprice.py` combines the out-of-fold predictions with final-model predictions for the test listings and price outliers, flags each listing, and writes `scored_listings.parquet`.

## Results

### Ranges

| Segment | Range around the prediction | Inside the range (test) | Above the range (test) |
|---|---|---|---|
| Apartments for sale | 0.81× to 1.26× | 81.2% | 9.9% |
| Villas for sale | 0.76× to 1.33× | 82.1% | 8.6% |
| Apartments for rent | 0.77× to 1.31× | 79.3% | 10.7% |
| Villas for rent | 0.75× to 1.39× | 83.9% | 9.1% |

The test listings were seen by neither the models nor the ratios, so the close match with the 80% target shows the ranges are well calibrated. The ranges are wider where the models are less accurate, villas and rentals.

### Scored listings

All 71,237 listings are scored. About 10% of each segment is above the range by construction: the range is set so that a tenth of listings fall above it.

| Segment | Listings | Above similar listings | Below |
|---|---|---|---|
| Apartments for sale | 37,695 | 3,781 (10.0%) | 3,711 |
| Villas for sale | 17,381 | 1,693 (9.7%) | 1,722 |
| Apartments for rent | 13,492 | 1,368 (10.1%) | 1,396 |
| Villas for rent | 2,669 | 262 (9.8%) | 262 |

Listings flagged `is_urgent` (a quick sale or "below market" in the title) are less often above the range (6.5% against 10%), which fits what their titles claim.

## Limitations

- **One range width per segment.** The range has the same relative width everywhere in a segment. Where the model is less accurate, more listings fall outside it: Maadi has 24% of apartment rentals above the range and 20% of apartment sales, twice the average. In those districts a flag means less, and a district-specific width would be fairer.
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

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Range | `src/price_range.py` | `fit_range()`, `predict_range()` |
| Scoring | `src/overprice.py` | `score_segment()`, `save_scored()`, `main()` |
| Out-of-fold predictions | `src/evaluation.py` | `cross_validate()` |
| Model refits | `src/train.py` | `fit_predict()`, `exclude_columns()` |

## Glossary

| Term | Definition |
|---|---|
| Above similar listings | Asking price above the range; the detector's flag |
| Price range | Predicted price × low ratio to predicted price × high ratio |
| Out-of-fold prediction | A prediction from a model fitted on the other folds, which never saw the listing |
| Coverage | The share of test listings whose asking price falls inside the range |
| Price outlier | A price per m² implausible for its location, left out of training but still scored |
