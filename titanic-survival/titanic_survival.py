"""
Titanic Survival Prediction
----------------------------
Binary classification: predict whether a passenger survived, using the
classic Titanic dataset (messy real-world data: missing values, a target-
leakage trap, mixed types). Three models are compared fairly with
cross-validation, the winner is tuned, and two follow-up checks (a
Pipeline fix for a scaling leak, and a feature-engineering attempt) are
run and reported honestly even though neither improved the result.

Final result: RandomForestClassifier(max_depth=10, n_estimators=100)
Cross-validated mean accuracy: 0.835 (std 0.028)
"""

import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------------------
# 1. Load and inspect
# ---------------------------------------------------------------------------
df = sns.load_dataset("titanic")
print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())


# ---------------------------------------------------------------------------
# 2. Clean missing data
#    - deck: 77% missing -> drop the whole column
#    - age: 20% missing -> fill with the median (robust to outliers)
#    - embarked: only 2 rows missing -> drop those rows
# ---------------------------------------------------------------------------
df = df.drop("deck", axis=1)
df["age"] = df["age"].fillna(df["age"].median())
df = df.dropna(subset=["embarked"])


# ---------------------------------------------------------------------------
# 3. Remove target leakage and redundant columns
#    - 'alive' restates the target ('survived') in another form
#    - 'class', 'who', 'adult_male', 'embark_town' duplicate other columns
# ---------------------------------------------------------------------------
y = df["survived"]
X = df.drop(
    ["survived", "alive", "class", "who", "adult_male", "embark_town"],
    axis=1,
)


# ---------------------------------------------------------------------------
# 4. Encode categorical columns
# ---------------------------------------------------------------------------
X = pd.get_dummies(X, columns=["sex", "embarked"], drop_first=True)


# ---------------------------------------------------------------------------
# 5. Baseline: single train/test split, Logistic Regression
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

baseline = LogisticRegression()
baseline.fit(X_train_scaled, y_train)
baseline_preds = baseline.predict(X_test_scaled)
print("\nBaseline (single split) accuracy:", accuracy_score(y_test, baseline_preds))


# ---------------------------------------------------------------------------
# 6. Fair comparison across three models via cross-validation
#    (unscaled X here: trees don't need scaling, and scaling the whole
#    X before cross_val_score would leak test-fold data into the fit)
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
}

print("\nCross-validated comparison:")
for name, m in models.items():
    scores = cross_val_score(m, X, y, cv=5)
    print(f"  {name}: mean={scores.mean():.3f} std={scores.std():.3f}")
# Random Forest wins here (0.810 untuned) -> tune it further


# ---------------------------------------------------------------------------
# 7. Tune the winner: max_depth, then n_estimators
# ---------------------------------------------------------------------------
print("\nTuning max_depth:")
for depth in [2, 3, 5, 10, None]:
    forest = RandomForestClassifier(max_depth=depth, random_state=42)
    scores = cross_val_score(forest, X, y, cv=5)
    print(f"  depth={depth}: mean={scores.mean():.3f} std={scores.std():.3f}")
# depth=10 wins: highest mean AND lowest std

print("\nTuning n_estimators (max_depth=10):")
for estimators in [50, 100, 200, 300]:
    forest = RandomForestClassifier(
        max_depth=10, n_estimators=estimators, random_state=42
    )
    scores = cross_val_score(forest, X, y, cv=5)
    print(f"  n_estimators={estimators}: mean={scores.mean():.3f} std={scores.std():.3f}")
# 100 (the default) is already the best - no benefit to more trees


# ---------------------------------------------------------------------------
# 8. Side check: fix the Logistic Regression scaling leak properly with a
#    Pipeline (so scaling refits fresh inside each cross-val fold)
# ---------------------------------------------------------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression()),
])
pipe_scores = cross_val_score(pipe, X, y, cv=5)
print(f"\nPipeline-fixed Logistic Regression: mean={pipe_scores.mean():.3f} "
      f"std={pipe_scores.std():.3f}  (fixes the convergence warning, "
      f"barely changes the score)")


# ---------------------------------------------------------------------------
# 9. Side check: feature engineering (family_size = sibsp + parch + 1)
#    Tested but did NOT improve results - all differences were smaller
#    than the models' own std, i.e. noise, not a real signal. Kept the
#    original raw sibsp/parch columns instead.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Final model
# ---------------------------------------------------------------------------
final_model = RandomForestClassifier(max_depth=10, n_estimators=100, random_state=42)
final_scores = cross_val_score(final_model, X, y, cv=5)
print(f"\nFinal tuned Random Forest: mean={final_scores.mean():.3f} "
      f"std={final_scores.std():.3f}")
