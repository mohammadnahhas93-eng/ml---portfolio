"""
California Housing Price Prediction
-------------------------------------
Regression: predict median house value for a California block group,
using sklearn's built-in California housing dataset. Unlike the Titanic
project, this dataset has no missing values and no leakage/redundant
columns to remove - the interesting decisions here are about model
choice, regularization, and how dataset size changes overfitting risk.

Final result: RandomForestRegressor(max_depth=20, n_estimators=100)
Cross-validated mean R^2: 0.654 (std 0.078)
"""

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error


# ---------------------------------------------------------------------------
# 1. Load and inspect
# ---------------------------------------------------------------------------
housing = fetch_california_housing(as_frame=True)
df = housing.frame
print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())  # none


# ---------------------------------------------------------------------------
# 2. Clean data - nothing to do, no missing values anywhere
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 3. Build X/y - every column here is a legitimate, independent feature
#    (checked each one against the target; nothing restates it, unlike
#    Titanic's 'alive'/'survived' leakage trap)
# ---------------------------------------------------------------------------
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]


# ---------------------------------------------------------------------------
# 4. Baseline: single train/test split, Linear Regression
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

baseline = LinearRegression()
baseline.fit(X_train, y_train)
baseline_preds = baseline.predict(X_test)

print("\nBaseline R^2:", baseline.score(X_test, y_test))
print("Baseline RMSE:", root_mean_squared_error(y_test, baseline_preds))
# MedHouseVal is in $100,000s, so RMSE is the average dollar error x $100k


# ---------------------------------------------------------------------------
# 5. Fair comparison across three models via cross-validation
# ---------------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Random Forest": RandomForestRegressor(),
}

print("\nCross-validated comparison:")
for name, m in models.items():
    scores = cross_val_score(m, X, y, cv=5)
    print(f"  {name}: mean={scores.mean():.3f} std={scores.std():.3f}")
# Ridge scores identically to plain Linear Regression here - with 20,640
# rows and only 8 features, Linear Regression wasn't overfitting, so
# Ridge's default penalty had nothing to fix.
# Random Forest wins -> tune it further.


# ---------------------------------------------------------------------------
# 6. Tune the winner: max_depth, then n_estimators
# ---------------------------------------------------------------------------
print("\nTuning max_depth:")
for depth in [2, 5, 10, 20, None]:
    forest = RandomForestRegressor(max_depth=depth, random_state=42)
    scores = cross_val_score(forest, X, y, cv=5)
    print(f"  depth={depth}: mean={scores.mean():.3f} std={scores.std():.3f}")
# depth=20 and None are statistically tied (difference smaller than std);
# picked depth=20 as the simpler/cheaper option for the same result.

print("\nTuning n_estimators (max_depth=20):")
for estimators in [50, 100, 200, 300]:
    forest = RandomForestRegressor(
        max_depth=20, n_estimators=estimators, random_state=42
    )
    scores = cross_val_score(forest, X, y, cv=5)
    print(f"  n_estimators={estimators}: mean={scores.mean():.3f} std={scores.std():.3f}")
# 100 (the default) is already enough - no real benefit past it.


# ---------------------------------------------------------------------------
# Final model
# ---------------------------------------------------------------------------
final_model = RandomForestRegressor(max_depth=20, n_estimators=100, random_state=42)
final_scores = cross_val_score(final_model, X, y, cv=5)
print(f"\nFinal tuned Random Forest: mean R^2={final_scores.mean():.3f} "
      f"std={final_scores.std():.3f}")
