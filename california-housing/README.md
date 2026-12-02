# California Housing Price Prediction

Regression project: predict the median house value for a California
block group, using sklearn's built-in California housing dataset.

## Problem

Given block-level features (median income, house age, average rooms,
population, location, etc.), predict `MedHouseVal`, a continuous target
in units of $100,000.

## Approach

1. **Inspected the data** — no missing values, and no leakage or
   redundant columns to remove (every feature here is independent and
   legitimate, unlike the Titanic project).
2. **Baseline**: a single train/test split with Linear Regression,
   evaluated with R² and RMSE (the right metrics for regression —
   not accuracy, which is for classification).
3. **Compared three models fairly** with 5-fold cross-validation:
   Linear Regression, Ridge, Random Forest.
4. **Tuned the winner** (Random Forest) by sweeping `max_depth` and
   `n_estimators`, applying a "is this difference real, or just
   noise?" check against each model's own std before trusting any
   improvement.

## Results

| Model | Cross-val mean R² | std |
|---|---|---|
| Linear Regression | 0.553 | 0.062 |
| Ridge | 0.553 | 0.062 |
| **Random Forest (tuned)** | **0.654** | **0.078** |

Final model: `RandomForestRegressor(max_depth=20, n_estimators=100)`

## What this project demonstrates

- Regression evaluation (R², RMSE) as distinct from classification
  metrics.
- Why regularization (Ridge) only helps when a model is actually
  overfitting — here it changed nothing, because Linear Regression
  wasn't overfitting with 20,640 rows and 8 features.
- Why dataset size changes the right hyperparameter value: unlimited
  tree depth overfit on the (smaller) Titanic dataset, but was fine
  here on a dataset 20x the size.
- Picking the simpler of two statistically-tied options instead of
  chasing the highest number on the page.

## Run it

```bash
pip install scikit-learn pandas
python housing_regression.py
```
