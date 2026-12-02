# Titanic Survival Prediction

Binary classification on the classic Titanic dataset: predict whether a
passenger survived, from genuinely messy real-world data (missing
values, mixed types, and a target-leakage trap).

## Problem

Given passenger attributes (class, sex, age, fare, family aboard, etc.),
predict the binary `survived` label.

## Approach

1. **Clean missing data** with three different strategies depending on
   how much was missing: dropped the `deck` column (77% missing),
   median-filled `age` (20% missing), dropped the 2 rows missing
   `embarked`.
2. **Removed target leakage**: the `alive` column restates the target
   in another form, and `class`, `who`, `adult_male`, `embark_town`
   duplicate other columns — all dropped before training.
3. **One-hot encoded** the remaining categorical columns (`sex`,
   `embarked`).
4. **Compared three models fairly** with 5-fold cross-validation:
   Logistic Regression, Decision Tree, Random Forest.
5. **Tuned the winner** (Random Forest) by sweeping `max_depth` and
   `n_estimators`.
6. **Fixed a scaling leak** in the Logistic Regression baseline with a
   `Pipeline`, so `StandardScaler` refits fresh inside each
   cross-validation fold instead of leaking test-fold data.
7. **Tried feature engineering** (`family_size = sibsp + parch + 1`) —
   tested honestly, found it didn't help, and kept the original
   columns instead of keeping a feature just because it seemed
   intuitive.

## Results

| Model | Cross-val mean accuracy | std |
|---|---|---|
| Logistic Regression | 0.791 | 0.021 |
| Decision Tree | 0.789 | 0.040 |
| **Random Forest (tuned)** | **0.835** | **0.028** |

Final model: `RandomForestClassifier(max_depth=10, n_estimators=100)`

## What this project demonstrates

- Handling missing data with a strategy matched to how much is missing,
  not a one-size-fits-all fix.
- Recognizing and removing target leakage before it silently inflates
  results.
- Comparing models with cross-validation instead of trusting a single
  train/test split.
- Hyperparameter tuning with a fair, repeatable sweep.
- Fixing a data-leakage bug in a preprocessing step with `Pipeline`.
- Testing a feature-engineering idea honestly, and reporting a negative
  result instead of cherry-picking only what worked.

## Run it

```bash
pip install scikit-learn pandas seaborn
python titanic_survival.py
```
