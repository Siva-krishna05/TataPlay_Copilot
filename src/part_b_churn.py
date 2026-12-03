
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. PROJECT PATHS AND DATA LOADING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")

print("\n" + "=" * 60)
print("PART B - CHURN PREDICTION")
print("=" * 60)

print("\nSubscribers:", subscribers.shape)
print("Recharges:", recharges.shape)


# ============================================================
# 2. FRAME THE CHURN PREDICTION PROBLEM
# ============================================================

print("\n2. PROBLEM FRAMING")

TARGET = "churned"

if TARGET not in subscribers.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

print("Target missing values:", subscribers[TARGET].isna().sum())
print("Target unique values:", sorted(subscribers[TARGET].dropna().unique()))

if subscribers[TARGET].isna().any():
    raise ValueError("Target column contains missing values.")

if not set(subscribers[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

class_counts = subscribers[TARGET].value_counts().sort_index()

total = len(subscribers)
churners = int(class_counts.get(1, 0))
stayers = int(class_counts.get(0, 0))

print("Target column:", TARGET)
print("Target type: Binary classification")
print("Total subscribers:", total)
print("Stayers:", stayers)
print("Churners:", churners)
print("Churn rate:", round(churners / total * 100, 2), "%")

print("Cost of missing a churner: INR 1200")
print("Cost of an unnecessary retention offer: INR 300")


# ============================================================
# 3. FEATURE ENGINEERING FROM RECHARGE DATA
# ============================================================

print("\n3. FEATURE ENGINEERING")

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Observation window: October 2025 to March 2026
recharges = recharges[
    (recharges["recharge_date"] <= SNAPSHOT_DATE) &
    (recharges["recharge_date"] > SNAPSHOT_DATE - pd.DateOffset(months=6))
].copy()

successful = recharges[
    recharges["status"] == "success"
].copy()

failed = recharges[
    recharges["status"] == "failed"
].copy()

# Count successful recharges
success_counts = (
    successful.groupby("subscriber_id")
    .size()
    .rename("n_success_6m")
)

# Count failed recharges
failed_counts = (
    failed.groupby("subscriber_id")
    .size()
    .rename("n_failed_6m")
)

# Latest successful recharge
last_success = (
    successful.groupby("subscriber_id")["recharge_date"]
    .max()
)

recency = (
    SNAPSHOT_DATE - last_success
).dt.days.rename("recency_days")

# Combine recharge features
recharge_features = pd.concat(
    [success_counts, failed_counts, recency],
    axis=1
)

# Merge with subscriber data
data = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left"
)

data["n_success_6m"] = data["n_success_6m"].fillna(0)
data["n_failed_6m"] = data["n_failed_6m"].fillna(0)

print("Modelling table shape:", data.shape)
print("Missing recency values:", data["recency_days"].isna().sum())


# ============================================================
# 4. DEFINE FEATURES AND IDENTIFY DATA LEAKAGE
# ============================================================

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

print("\nFeature count:")
print("Numeric:", len(NUMERIC_FEATURES))
print("Categorical:", len(CATEGORICAL_FEATURES))
print("Total:", len(FEATURES))

print("\nLeakage columns:", LEAKAGE_COLUMNS)

# Convert numeric features safely
for col in NUMERIC_FEATURES:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data["next_cycle_recharge_inr"] = pd.to_numeric(
    data["next_cycle_recharge_inr"],
    errors="coerce"
)

# Main modelling data
X = data[FEATURES].copy()
y = data[TARGET].astype(int)

# First split: 80% train/validation and 20% test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second split: 60% train and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

print("\nDATA SPLIT")
print("Training:", X_train.shape, "Churners:", y_train.sum())
print("Validation:", X_val.shape, "Churners:", y_val.sum())
print("Testing:", X_test.shape, "Churners:", y_test.sum())


# ============================================================
# 5. PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor(numeric_cols, categorical_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])


preprocessor = create_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

# Fit only on training data
X_train_transformed = preprocessor.fit_transform(X_train)
X_val_transformed = preprocessor.transform(X_val)

print("\nPREPROCESSING")

if hasattr(X_train_transformed, "toarray"):
    transformed_array = X_train_transformed.toarray()
else:
    transformed_array = X_train_transformed

print("Output columns:", transformed_array.shape[1])
print(
    "Missing values after transformation:",
    np.isnan(transformed_array).sum()
)

# Learned median age
num_pipeline = preprocessor.named_transformers_["num"]

age_index = NUMERIC_FEATURES.index("age")
median_age = num_pipeline.named_steps["imputer"].statistics_[age_index]

# Training scaler mean for tenure
tenure_index = NUMERIC_FEATURES.index("tenure_months")

scaler_mean = num_pipeline.named_steps["scaler"].mean_[tenure_index]
full_data_mean = data["tenure_months"].mean()

print("Learned median age:", median_age)
print("Training scaler tenure mean:", round(scaler_mean, 2))
print("Full-data tenure mean:", round(full_data_mean, 2))


# ============================================================
# 6. LEAKAGE EXPERIMENT
# ============================================================

print("\nLEAKAGE EXPERIMENT")

leak_num = NUMERIC_FEATURES + [
    "next_cycle_recharge_inr"
]

leak_cat = CATEGORICAL_FEATURES + [
    "closure_request_logged"
]

X_leak = data[FEATURES + LEAKAGE_COLUMNS].copy()

for col in leak_num:
    X_leak[col] = pd.to_numeric(
        X_leak[col],
        errors="coerce"
    )

# Use exactly the same training and validation subscribers
X_leak_train = X_leak.loc[X_train.index].copy()
X_leak_val = X_leak.loc[X_val.index].copy()

y_leak_train = y_train.copy()
y_leak_val = y_val.copy()

leak_preprocessor = create_preprocessor(
    leak_num,
    leak_cat
)

leaky_model = Pipeline([
    ("preprocessor", leak_preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

leaky_model.fit(X_leak_train, y_leak_train)

leak_predictions = leaky_model.predict(X_leak_val)

# Correct model without leakage
clean_rf = Pipeline([
    ("preprocessor", create_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

clean_rf.fit(X_train, y_train)

clean_predictions = clean_rf.predict(X_val)

print("\nWITH LEAKAGE")
print("Accuracy:", round(accuracy_score(y_leak_val, leak_predictions), 3))
print("Churn F1:", round(f1_score(y_leak_val, leak_predictions, zero_division=0), 3))

print("\nWITHOUT LEAKAGE")
print("Accuracy:", round(accuracy_score(y_val, clean_predictions), 3))
print("Churn F1:", round(f1_score(y_val, clean_predictions, zero_division=0), 3))


# ============================================================
# 7. BASELINE MODEL
# ============================================================

print("\nBASELINE MODEL")

baseline_predictions = np.zeros(len(y_val), dtype=int)

print("Accuracy:", round(accuracy_score(y_val, baseline_predictions), 3))
print("Churn F1:", round(f1_score(y_val, baseline_predictions, zero_division=0), 3))


# ============================================================
# 8. LOGISTIC REGRESSION
# ============================================================

print("\nLOGISTIC REGRESSION")

logistic_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_pipeline.fit(X_train, y_train)

logistic_predictions = logistic_pipeline.predict(X_val)

print("Accuracy:", round(accuracy_score(y_val, logistic_predictions), 3))
print("Precision:", round(precision_score(y_val, logistic_predictions, zero_division=0), 3))
print("Recall:", round(recall_score(y_val, logistic_predictions, zero_division=0), 3))
print("F1:", round(f1_score(y_val, logistic_predictions, zero_division=0), 3))


# ============================================================
# 9. DECISION TREE AND RANDOM FOREST
# ============================================================

print("\nDECISION TREE")

tree_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )),
    ("model", DecisionTreeClassifier(random_state=42))
])

tree_pipeline.fit(X_train, y_train)

tree_train_predictions = tree_pipeline.predict(X_train)
tree_val_predictions = tree_pipeline.predict(X_val)

print("Training accuracy:",
      round(accuracy_score(y_train, tree_train_predictions), 3))

print("Validation F1:",
      round(f1_score(y_val, tree_val_predictions, zero_division=0), 3))


print("\nRANDOM FOREST")

rf_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)

rf_train_predictions = rf_pipeline.predict(X_train)
rf_val_predictions = rf_pipeline.predict(X_val)

print("Training accuracy:",
      round(accuracy_score(y_train, rf_train_predictions), 3))

print("Validation F1:",
      round(f1_score(y_val, rf_val_predictions, zero_division=0), 3))


# ============================================================
# 10. DECISION TREE MAX_DEPTH EXPERIMENT
# ============================================================

print("\nDECISION TREE DEPTH EXPERIMENT")

for depth in range(1, 11):

    model = Pipeline([
        ("preprocessor", create_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES
        )),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    train_acc = accuracy_score(y_train, train_pred)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)

    print(
        f"Depth {depth:2d} | "
        f"Train Accuracy: {train_acc:.3f} | "
        f"Validation F1: {val_f1:.3f}"
    )


# ============================================================
# 11. CROSS-VALIDATION AND GRID SEARCH
# ============================================================

print("\nGRID SEARCH")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Logistic Regression grid search
log_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

log_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=log_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

log_search.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION GRID")
print("Combinations:", len(log_search.cv_results_["params"]))
print("Best parameters:", log_search.best_params_)
print("Best CV F1:", round(log_search.best_score_, 3))

log_std = log_search.cv_results_["std_test_score"][
    log_search.best_index_
]

print("CV F1 standard deviation:", round(log_std, 3))


# Random Forest grid search
rf_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    estimator=Pipeline([
        ("preprocessor", create_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES
        )),
        ("model", RandomForestClassifier(random_state=42))
    ]),
    param_grid=rf_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

rf_search.fit(X_train, y_train)

print("\nRANDOM FOREST GRID")
print("Combinations:", len(rf_search.cv_results_["params"]))
print("Expected model fits:", len(rf_search.cv_results_["params"]) * 5)
print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))

rf_std = rf_search.cv_results_["std_test_score"][
    rf_search.best_index_
]

print("CV F1 standard deviation:", round(rf_std, 3))


# ============================================================
# 12. THRESHOLD TUNING USING BUSINESS COST
# ============================================================

print("\nTHRESHOLD TUNING")

MISS_COST = 1200
OFFER_COST = 300


def calculate_cost(y_true, predictions):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (fn * MISS_COST) + (fp * OFFER_COST)

    return cost, tn, fp, fn, tp


def find_best_threshold(model, X_validation, y_validation):

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    results = []

    for threshold in np.arange(0.10, 0.901, 0.05):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        cost, tn, fp, fn, tp = calculate_cost(
            y_validation,
            predictions
        )

        results.append({
            "threshold": round(float(threshold), 2),
            "cost": cost,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        })

    results_df = pd.DataFrame(results)

    best = results_df.loc[
        results_df["cost"].idxmin()
    ]

    print("\nThreshold cost table:")
    print(results_df.to_string(index=False))

    return float(best["threshold"]), int(best["cost"])


best_logistic = log_search.best_estimator_
best_rf = rf_search.best_estimator_

log_threshold, log_val_cost = find_best_threshold(
    best_logistic,
    X_val,
    y_val
)

rf_threshold, rf_val_cost = find_best_threshold(
    best_rf,
    X_val,
    y_val
)

print("\nBEST LOGISTIC THRESHOLD:", log_threshold)
print("Validation cost: INR", log_val_cost)

print("\nBEST RANDOM FOREST THRESHOLD:", rf_threshold)
print("Validation cost: INR", rf_val_cost)


# ============================================================
# 13. SELECT MODEL USING VALIDATION COST ONLY
# ============================================================

if rf_val_cost <= log_val_cost:

    selected_model = best_rf
    selected_threshold = rf_threshold
    selected_name = "Random Forest"

else:

    selected_model = best_logistic
    selected_threshold = log_threshold
    selected_name = "Logistic Regression"

print("\nSELECTED MODEL:", selected_name)
print("Selected threshold:", selected_threshold)
print("Validation cost: INR", min(rf_val_cost, log_val_cost))


# ============================================================
# 14. FINAL TEST EVALUATION - ONLY ONCE
# ============================================================

print("\nFINAL TEST EVALUATION")

test_probabilities = selected_model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

test_cost, tn, fp, fn, tp = calculate_cost(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

print("Model:", selected_name)
print("Threshold:", selected_threshold)

print("\nConfusion Matrix Counts")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nTest Metrics")
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1:", round(f1, 3))
print("Total business cost: INR", test_cost)

no_action_cost = int(y_test.sum()) * MISS_COST

offer_everyone_cost = (
    int((y_test == 0).sum()) * OFFER_COST
)

print("\nBUSINESS POLICY COMPARISON")
print("No action cost: INR", no_action_cost)
print("Offer everybody cost: INR", offer_everyone_cost)
print("Model cost: INR", test_cost)

print(
    "Percentage of no-action cost:",
    round(test_cost / no_action_cost * 100, 2),
    "%"
)

print("\nACCEPTANCE CHECKS")
print("Cost <= 74160:", test_cost <= 74160)
print("Recall >= 0.55:", recall >= 0.55)
print("F1 >= 0.50:", f1 >= 0.50)


# ============================================================
# 15. FEATURE IMPORTANCE - RANDOM FOREST
# ============================================================

print("\nRANDOM FOREST FEATURE IMPORTANCE")

rf_preprocessor = best_rf.named_steps["preprocessor"]
rf_estimator = best_rf.named_steps["model"]

feature_names = rf_preprocessor.get_feature_names_out()
importances = rf_estimator.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(
    "importance",
    ascending=False
)

print(importance_df.head(5).to_string(index=False))


# ============================================================
# 16. LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

print("\nLOGISTIC REGRESSION COEFFICIENTS")

log_preprocessor = best_logistic.named_steps["preprocessor"]
log_estimator = best_logistic.named_steps["model"]

log_feature_names = log_preprocessor.get_feature_names_out()
coefficients = log_estimator.coef_[0]

coefficient_df = pd.DataFrame({
    "feature": log_feature_names,
    "coefficient": coefficients
})

important_log_features = [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m"
]

print(
    coefficient_df[
        coefficient_df["feature"].isin(important_log_features)
    ].to_string(index=False)
)


# ============================================================
# 17. SAVE MODEL AND VERIFY RELOADING
# ============================================================

print("\nSAVING MODEL")

model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(selected_model, model_path)

print("Model saved:", model_path)

loaded_model = joblib.load(model_path)

reloaded_probabilities = loaded_model.predict_proba(
    X_test
)[:, 1]

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

print(
    "Predictions reproduced exactly:",
    np.array_equal(test_predictions, reloaded_predictions)
)


# ============================================================
# 18. SAVE TEST SCORES FOR PART C
# ============================================================

test_scores = pd.DataFrame({
    "subscriber_id": data.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores_path = OUTPUT_DIR / "test_scores.csv"

test_scores.to_csv(
    test_scores_path,
    index=False
)

print("\nTEST SCORES SAVED")
print("File:", test_scores_path)
print("Rows:", len(test_scores))
print("Columns:", test_scores.columns.tolist())


# ============================================================
# 19. COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("PART B EXECUTION COMPLETED")
print("=" * 60)

print("Selected model:", selected_name)
print("Selected threshold:", selected_threshold)
print("Test business cost: INR", test_cost)

print("\nGenerated files:")
print("1. outputs/churn_model.joblib")
print("2. outputs/test_scores.csv")

print("\nNext: Part C - Segments, Spend Model and Revenue at Risk")
