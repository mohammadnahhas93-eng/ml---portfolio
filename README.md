# ML Portfolio

A small, growing collection of end-to-end machine learning projects —
real datasets, honest results (including the things that didn't work),
and the reasoning behind each decision, not just the code.

## Projects

### [Titanic Survival Prediction](titanic-survival/)
Binary classification on messy real-world data (missing values, mixed
types, a target-leakage trap). Compared Logistic Regression, Decision
Tree, and Random Forest; tuned the winner to **0.835 cross-validated
accuracy**.

### [California Housing Price Prediction](california-housing/)
Regression on a clean built-in dataset. Compared Linear Regression,
Ridge, and Random Forest; tuned the winner to **0.654 cross-validated
R²**.

## Approach across both projects

Every project here follows the same disciplined process:

1. Load and inspect the data before touching anything.
2. Clean missing data with a strategy matched to how much is actually
   missing.
3. Check for target leakage and redundant columns before building
   features.
4. Compare multiple models fairly with cross-validation, never a
   single train/test split.
5. Tune the winning model with a repeatable sweep.
6. Only trust a score difference that's bigger than the model's own
   variance (std) across folds — otherwise it's noise, not signal.

## Stack

Python, pandas, scikit-learn.
