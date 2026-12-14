# Price Models Architecture

**Author:** Marwan Ashraf
**Last updated:** December 2026

## Overview

Four price models, one per segment (apartments for sale, villas for sale, apartments for rent, villas for rent), estimate the asking price of a listing from its location, size, type and the features read from its title. The segments have very different price scales, so each has its own model, chosen from three candidates and tuned on its own data.

Every model is judged against a simple baseline: the median price per m² of the listing's location, times its size. All four models beat it by a wide margin.

| Segment | Model | Typical error, cross-validation | Typical error, test | Baseline, test |
|---|---|---|---|---|
| Apartments for sale | Gradient boosting | 10.4% | 10.0% | 13.8% |
| Villas for sale | Gradient boosting | 12.7% | 12.3% | 18.0% |
| Apartments for rent | Gradient boosting | 12.1% | 12.7% | 21.4% |
| Villas for rent | Random forest | 14.0% | 14.2% | 25.0% |

The typical error is the median absolute percentage error: half the listings are predicted closer than this to their asking price. Rent prices are monthly.

For sales the random forest scores best, but its files are too large to serve from the app, so the best model under the size limit is the one saved (see [Model size](#model-size)).

## Architecture Diagram

```mermaid
flowchart TD
    A[(segment tables<br/>from features.py)] --> B["load_segment()<br/>drop price outliers"]
    B --> C["tune_candidates()<br/>grid search on 5 grouped folds"]
    C --> D["compare_candidates()<br/>baseline, ridge, random forest,<br/>gradient boosting"]
    D --> E{"combined_with<br/>configured?"}
    E -->|villas_rent| F["compare_combined()<br/>train with apartment rentals"]
    E -->|other segments| G["save_model()<br/>best candidate under<br/>the size limit"]
    F --> G
    G --> H[(data/models/segment.joblib)]
    H --> I["explain.py<br/>importance + typical listing"]
    D --> J[(data/models/results/)]
    I --> J
```

## Components

### Evaluation

**Location**: `src/evaluation.py`

**Key Functions**:
- `load_segment()` - Loads a segment table and leaves out the rows flagged `is_price_outlier`, whose prices are implausible for their location
- `cross_validate()` - Out-of-fold predictions on the train rows: each fold is predicted by a model fitted on the other four, so no listing is predicted by a model that saw it or any of its near-duplicates
- `score()` - Typical error (median absolute % error), mean error, share within 10% and 20%, and R² on log price
- `score_by_district()` - The same scores per district, as New Cairo holds about half the data and could hide weak districts
- `evaluate()` - Scores a model out-of-fold and on the test rows, and saves both
- `predict_baseline()` - The location median price per m² times size, falling back to the district and then the segment when a location has fewer than 20 rows

Models are chosen on cross-validation only. The test rows are scored for every candidate but never used to choose, so the test score is an honest estimate.

### Training

**Location**: `src/train.py`

**Key Functions**:
- `exclude_columns()` - Removes columns that carry nothing in a segment: floor level for villas (always "independent unit"), and payment option, ownership and completion status for rentals (always empty)
- `prepare_features()` - Selects the inputs; missing categories become "unknown", and size enters as its log
- `build_model()` - Builds one candidate as a pipeline from raw inputs to log price per m²
- `fit_predict()` - Fits a candidate and returns predicted prices
- `tune_candidates()` - Grid search for the two tree models
- `compare_candidates()` - Scores the baseline and all candidates, picks the lowest cross-validation error
- `compare_combined()` - For villa rentals, also trains together with apartment rentals and keeps that model only if it scores better
- `save_model()` - Fits a candidate on all train rows and saves it, compressed, with its parameters and column lists. A file over `models.max_model_mb` is deleted and the next candidate in the ranking is tried

**What the models predict.** The target is the log of the price per m². Location sets the price per m² far more than size does, and the log keeps the expensive tail from dominating the fit. The predicted price is the predicted price per m² times the size.

**How inputs are encoded.**

| Inputs | Encoding |
|---|---|
| Size, bedrooms, bathrooms | Numbers (size as its log) |
| Amenities and title flags (corner, garden, urgent) | 0/1 |
| District, subtype, furnishing, finishing, view, floor level, payment option, ownership, completion status | Categories: one-hot for ridge, ordinal codes for the random forest, native categories for gradient boosting |
| Location and area | Target encoding: the mean log price per m² of each place, cross-fitted inside training so a listing's own price never feeds its encoding |

Missing categories are kept as their own "unknown" value rather than imputed, as the gap itself is informative: sellers of ready units rarely state the finishing.

**Candidates.**

| Candidate | Why it is tried |
|---|---|
| Ridge | A linear reference; shows how much a flexible model adds |
| Random forest | Robust with little tuning, handles interactions between location and type |
| Gradient boosting (`HistGradientBoostingRegressor`) | Usually the strongest on tabular data, native support for categories |

### Explanations

**Location**: `src/explain.py`

**Key Functions**:
- `permutation_importance()` - Shuffles each input across the test listings in turn and measures how much the typical error rises. A large rise means the model relies on that input
- `build_reference()` - The typical listing of a segment: the most common value of each category, the median of each number. Saved next to the model
- `explain_listing()` - Explains one estimate: each input is set to the typical listing's value in turn, and the change in predicted price per m² is that input's effect, in percent

SHAP was the first plan for explanations, but it depends on `numba` and `llvmlite`, which are heavy to install and would have to ship with the app. These two methods use only scikit-learn and work for any of the models.

## Data Flow

1. `features.py` writes the four segment tables with their `split`, `fold` and `is_price_outlier` columns.
2. `train.py <segment>` loads a segment, tunes, compares, and saves the best model to `data/models/<segment>.joblib`.
3. `explain.py` loads each saved model, ranks its inputs and saves the typical listing to `data/models/<segment>_reference.json`.
4. All scores, tuning trials, chosen parameters, per-district errors and importance charts go to `data/models/results/`.

## Results

### Candidates per segment

Typical error in percent, cross-validation / test.

| Segment | Baseline | Ridge | Random forest | Gradient boosting |
|---|---|---|---|---|
| Apartments for sale | 14.2 / 13.8 | 13.7 / 13.9 | 10.1 / 9.6 | **10.4 / 10.0** |
| Villas for sale | 18.9 / 18.0 | 17.4 / 17.4 | 12.1 / 11.5 | **12.7 / 12.3** |
| Apartments for rent | 23.1 / 21.4 | 15.1 / 14.3 | 12.3 / 12.5 | **12.1 / 12.7** |
| Villas for rent | 23.1 / 25.0 | 17.4 / 17.9 | **14.0 / 14.2** | 14.3 / 14.0 |

The saved model is in bold. Random forest and gradient boosting are close everywhere. The choice is made on cross-validation, so apartment rent goes to gradient boosting by 0.2 points even though its test score is slightly behind. For sales the random forest wins but is over the size limit, so gradient boosting is saved.

The rent models gain the most over the baseline, as the baseline ignores furnishing, which is worth about 83% per m² for apartment rentals. Even ridge, a linear model, cuts the rent error from 23% to 15%.

### Tuned parameters

| Segment | Model | Parameters |
|---|---|---|
| Apartments for sale | Gradient boosting | `learning_rate` 0.06, `max_leaf_nodes` 127, `min_samples_leaf` 10 |
| Villas for sale | Gradient boosting | `learning_rate` 0.03, `max_leaf_nodes` 127, `min_samples_leaf` 30 |
| Apartments for rent | Gradient boosting | `learning_rate` 0.03, `max_leaf_nodes` 127, `min_samples_leaf` 10 |
| Villas for rent | Random forest | `max_features` 0.7, `min_samples_leaf` 2 |

Random forests use 300 trees and gradient boosting 500 iterations. For apartments for sale, tuning lowered the random forest's error from 10.5% to 10.1%. Several best settings sit at the edge of their grids, so a wider search may gain a little more.

### Model size

The app downloads all four models and keeps them in memory on a small free server. A random forest of 300 deep trees grows with the data: the apartment sale forest is 769 MB on disk, 175 MB compressed, and the villa sale forest 82 MB compressed. Gradient boosting models are 1-3 MB.

| Segment | Saved model | Size (compressed) | Cost against the random forest |
|---|---|---|---|
| Apartments for sale | Gradient boosting | 2.3 MB | +0.3 points cross-validation, +0.4 test |
| Villas for sale | Gradient boosting | 2.6 MB | +0.6 points cross-validation, +0.8 test |
| Apartments for rent | Gradient boosting | 1.1 MB | none, it was chosen anyway |
| Villas for rent | Random forest | 7.5 MB | none |

Half a point of typical error was judged a fair price for a model that loads in a second. Fewer or shallower trees would shrink the forests too, but they would lose their edge over gradient boosting.

### Combined rent model

Villa rentals have only 2,669 listings, so a model trained on all rentals, with property type as an input, was tried for them. It scored 14.6% in cross-validation against 14.0% for the villa-only model (both 14.2% on test), so the villa-only model is kept. Villa rents follow different patterns, and apartment data doesn't help.

### Errors by district

The models are most accurate where data is plentiful. Cross-validation typical error for the largest districts:

| Segment | New Cairo | Next largest districts |
|---|---|---|
| Apartments for sale | 10.0% | Madinaty 9.5%, Mostakbal City 10.5%, New Capital City 11.7% |
| Villas for sale | 12.4% | New Capital City 10.8%, Madinaty 12.6%, Mostakbal City 13.9% |
| Apartments for rent | 11.5% | Madinaty 11.4%, Katameya 13.3%, Maadi 27.8% |
| Villas for rent | 12.8% | Katameya 14.2%, Madinaty 19.9% |

Maadi rentals (27.8%), Maadi apartment sales (18.8%) and Madinaty villa rentals (19.9%) are the weakest spots. Maadi has few listings per location and very mixed housing stock. Many Madinaty listings have only the district as their location.

### What the models rely on

The rise in typical error, in points, when each input is shuffled on the test listings:

| Segment | Top inputs |
|---|---|
| Apartments for sale | location 24.5, size 3.3, payment option 2.8, district 1.9, finishing 1.1, ownership 1.0 |
| Villas for sale | location 11.8, size 6.6, payment option 3.4, subtype 3.3, area 1.6, district 1.3 |
| Apartments for rent | location 23.1, furnished 9.8, size 7.8, area 1.4, district 1.4 |
| Villas for rent | location 14.4, size 10.0, furnished 6.5, area 1.6, subtype 0.8 |

Location dominates everywhere. For sales, payment option matters: installment listings ask more than cash ones, as the price includes the financing. For rentals, furnishing is the second driver. The title features (finishing, view, corner, garden, urgent) add less individually, finishing being the strongest.

## Configuration

All settings are in the `models` section of `config.yaml`, plus `features.random_seed` and `features.min_location_rows`.

| Key | Used for |
|---|---|
| `models.models_directory` | Saved models and typical listings |
| `models.results_directory` | Scores, tuning trials, parameters, importance |
| `models.segments` | The segments explained by `explain.py` |
| `models.numeric_columns`, `flag_columns`, `category_columns`, `target_encoded_columns` | The model inputs (amenities come from `data_source.real_estate_website.features_list`) |
| `models.candidates` | The candidates compared |
| `models.search` | Parameter grids for tuning |
| `models.excluded_columns` | Inputs left out per segment |
| `models.combined_with` | Segments that also try a combined model |
| `models.importance_repeats` | Shuffles per input for importance |
| `models.max_model_mb` | Largest model file kept (50 MB) |

## Running

From the repository root:
- Baseline only: `uv run python -m src.evaluation`
- Train one segment: `uv run python -m src.train apartments_sale` (about 10 minutes for the largest segment, most of it tuning)
- Explain all saved models: `uv run python -m src.explain`

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Scoring and baseline | `src/evaluation.py` | `load_segment()`, `cross_validate()`, `score()`, `score_by_district()`, `evaluate()`, `predict_baseline()` |
| Inputs | `src/train.py` | `exclude_columns()`, `prepare_features()` |
| Models | `src/train.py` | `build_model()`, `fit_predict()` |
| Selection | `src/train.py` | `tune_candidates()`, `compare_candidates()`, `compare_combined()` |
| Saving | `src/train.py` | `save_model()`, `main()` |
| Explanations | `src/explain.py` | `permutation_importance()`, `build_reference()`, `explain_listing()`, `explain_segment()` |
| Logger | `src/utils.py` | `get_logger()` |

## Glossary

| Term | Definition |
|---|---|
| Typical error | Median absolute percentage error between predicted and asking price |
| Baseline | Location median price per m² times size; the score to beat |
| Out-of-fold | Predicted by a model that did not train on that listing's fold |
| Target encoding | Replacing a place name with the mean log price per m² of its listings, computed inside training |
| Candidate | One of the model types compared: ridge, random forest, gradient boosting |
| Permutation importance | The rise in error when an input is shuffled, breaking its link with the price |
| Typical listing | The segment's most common values, the reference point for explaining one estimate |
