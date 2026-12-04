from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ------------------------------------------------------------
# 1. FILE LOCATIONS AND PROJECT SETTINGS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
CLEAN_DATA_DIR = PROJECT_DIR / "data" / "clean"
RESULTS_DIR = PROJECT_DIR / "outputs"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

AS_OF_DATE = pd.Timestamp("2026-03-31")
RANDOM_STATE = 42

MISSED_CHURN_COST = 1200
UNNECESSARY_OFFER_COST = 300


# ------------------------------------------------------------
# 2. LOAD THE CLEAN DATA
# ------------------------------------------------------------

def load_project_data():
    subscriber_df = pd.read_csv(CLEAN_DATA_DIR / "subscribers.csv")
    recharge_df = pd.read_csv(CLEAN_DATA_DIR / "recharges.csv")

    print("\n" + "=" * 58)
    print("PART B - SUBSCRIBER CHURN PREDICTION")
    print("=" * 58)

    return subscriber_df, recharge_df


# ------------------------------------------------------------
# 3. CHECK THE TARGET COLUMN AND CHURN DISTRIBUTION
# ------------------------------------------------------------

def inspect_churn_target(subscriber_df):
    target_column = "churned"

    if target_column not in subscriber_df.columns:
        raise ValueError(f"Missing target column: {target_column}")

    if subscriber_df[target_column].isna().any():
        raise ValueError("The churn target contains missing values.")

    if not set(subscriber_df[target_column].unique()).issubset({0, 1}):
        raise ValueError("The churn target must contain only 0 and 1.")

    counts = subscriber_df[target_column].value_counts()
    total_count = len(subscriber_df)
    churn_count = int(counts.get(1, 0))
    stay_count = int(counts.get(0, 0))

    print("\n1. CHURN PROBLEM")
    print("Target:", target_column)
    print("Problem type: Binary classification")
    print("Total subscribers:", total_count)
    print("Subscribers who stayed:", stay_count)
    print("Subscribers who churned:", churn_count)
    print("Churn rate:", round(churn_count / total_count * 100, 2), "%")
    print("Cost of missing a churner: INR", MISSED_CHURN_COST)
    print("Cost of an unnecessary offer: INR", UNNECESSARY_OFFER_COST)

    return target_column


# ------------------------------------------------------------
# 4. CREATE FEATURES FROM THE RECHARGE HISTORY
# ------------------------------------------------------------

def build_recharge_features(recharge_df):
    recharge_df = recharge_df.copy()

    recharge_df["recharge_date"] = pd.to_datetime(
        recharge_df["recharge_date"], errors="coerce"
    )
    recharge_df["status"] = (
        recharge_df["status"].astype(str).str.strip().str.lower()
    )

    window_start = AS_OF_DATE - pd.DateOffset(months=6)

    before_snapshot = recharge_df[
        recharge_df["recharge_date"] <= AS_OF_DATE
    ].copy()

    six_months = before_snapshot[
        before_snapshot["recharge_date"] > window_start
    ].copy()

    successful_six_months = six_months[
        six_months["status"] == "success"
    ]
    failed_six_months = six_months[
        six_months["status"] == "failed"
    ]

    success_total = (
        successful_six_months.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_total = (
        failed_six_months.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Recency is calculated using all successful recharges
    # up to the snapshot date, not only the six-month window.
    all_successful = before_snapshot[
        before_snapshot["status"] == "success"
    ]

    last_success_date = all_successful.groupby("subscriber_id")[
        "recharge_date"
    ].max()

    days_since_success = (
        AS_OF_DATE - last_success_date
    ).dt.days.rename("recency_days")

    features = pd.concat(
        [success_total, failed_total, days_since_success], axis=1
    )

    print("\n2. RECHARGE FEATURES")

    return features


def join_subscriber_and_recharge_data(subscriber_df, recharge_features):
    model_df = subscriber_df.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    model_df["n_success_6m"] = model_df["n_success_6m"].fillna(0)
    model_df["n_failed_6m"] = model_df["n_failed_6m"].fillna(0)

    return model_df


# ------------------------------------------------------------
# 5. CHOOSE MODEL INPUTS AND EXCLUDE LEAKAGE COLUMNS
# ------------------------------------------------------------

NUMBER_COLUMNS = [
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
    "recency_days",
]

CATEGORY_COLUMNS = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

MODEL_INPUTS = NUMBER_COLUMNS + CATEGORY_COLUMNS

FUTURE_OR_LEAK_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
]


def prepare_model_data(model_df):
    model_df = model_df.copy()

    for column in NUMBER_COLUMNS:
        model_df[column] = pd.to_numeric(
            model_df[column], errors="coerce"
        )

    model_df["next_cycle_recharge_inr"] = pd.to_numeric(
        model_df["next_cycle_recharge_inr"], errors="coerce"
    )

    predictors = model_df[MODEL_INPUTS].copy()
    target = model_df["churned"].astype(int)

    print("\n3. MODEL INPUTS")
    print("Numeric feature count:", len(NUMBER_COLUMNS))
    print("Categorical feature count:", len(CATEGORY_COLUMNS))
    print("Total feature count:", len(MODEL_INPUTS))
    print("Excluded leakage columns:", FUTURE_OR_LEAK_COLUMNS)

    return model_df, predictors, target


# ------------------------------------------------------------
# 6. SPLIT DATA INTO TRAINING, VALIDATION AND TEST SETS
# ------------------------------------------------------------

def split_data(predictors, target):
    x_train_valid, x_test, y_train_valid, y_test = train_test_split(
        predictors,
        target,
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train_valid,
        y_train_valid,
        test_size=0.25,
        stratify=y_train_valid,
        random_state=RANDOM_STATE,
    )

    print("\n4. DATA SPLIT")
    print("Training rows:", len(x_train), "| Churners:", int(y_train.sum()))
    print("Validation rows:", len(x_valid), "| Churners:", int(y_valid.sum()))
    print("Test rows:", len(x_test), "| Churners:", int(y_test.sum()))

    return x_train, x_valid, x_test, y_train, y_valid, y_test
# ------------------------------------------------------------
# 7. PREPROCESSING PIPELINE
# ------------------------------------------------------------

def make_preprocessor(numeric_columns, categorical_columns):
    numeric_steps = Pipeline(
        steps=[
            ("fill_missing", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    category_steps = Pipeline(
        steps=[
            ("fill_missing", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, numeric_columns),
            ("category", category_steps, categorical_columns),
        ]
    )


def check_preprocessing(preprocessor, x_train, x_valid, model_df):
    train_ready = preprocessor.fit_transform(x_train)
    valid_ready = preprocessor.transform(x_valid)

    if hasattr(train_ready, "toarray"):
        train_array = train_ready.toarray()
    else:
        train_array = np.asarray(train_ready)

    if hasattr(valid_ready, "toarray"):
        valid_array = valid_ready.toarray()
    else:
        valid_array = np.asarray(valid_ready)

    train_missing = int(np.isnan(train_array).sum())
    valid_missing = int(np.isnan(valid_array).sum())

    print("\n5. PREPROCESSING CHECK")
    print("Output columns:", train_ready.shape[1])
    print("Missing values in transformed training data:", train_missing)
    print("Missing values in transformed validation data:", valid_missing)

    if train_missing != 0 or valid_missing != 0:
        raise ValueError("Missing values remain after preprocessing.")

    numeric_steps = preprocessor.named_transformers_["numeric"]

    age_position = NUMBER_COLUMNS.index("age")
    tenure_position = NUMBER_COLUMNS.index("tenure_months")

    learned_age_median = numeric_steps.named_steps[
        "fill_missing"
    ].statistics_[age_position]

    training_tenure_mean = numeric_steps.named_steps[
        "scale"
    ].mean_[tenure_position]

    full_tenure_mean = pd.to_numeric(
        model_df["tenure_months"], errors="coerce"
    ).mean()

    print("Learned median age:", learned_age_median)
    print("Training scaler tenure mean:", round(training_tenure_mean, 2))
    print("Full-data tenure mean:", round(full_tenure_mean, 2))


# ------------------------------------------------------------
# 8. SHOW WHY DATA LEAKAGE IS A PROBLEM
# ------------------------------------------------------------

def run_leakage_comparison(model_df, x_train, x_valid, y_train, y_valid):
    extra_numeric = NUMBER_COLUMNS + ["next_cycle_recharge_inr"]
    extra_categories = CATEGORY_COLUMNS + ["closure_request_logged"]

    leaky_inputs = model_df[MODEL_INPUTS + FUTURE_OR_LEAK_COLUMNS].copy()

    for column in extra_numeric:
        leaky_inputs[column] = pd.to_numeric(
            leaky_inputs[column], errors="coerce"
        )

    leaky_train = leaky_inputs.loc[x_train.index]
    leaky_valid = leaky_inputs.loc[x_valid.index]

    leaky_pipeline = Pipeline(
        steps=[
            (
                "prepare",
                make_preprocessor(extra_numeric, extra_categories),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    leaky_pipeline.fit(leaky_train, y_train)
    leaky_predictions = leaky_pipeline.predict(leaky_valid)

    clean_pipeline = Pipeline(
        steps=[
            (
                "prepare",
                make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    clean_pipeline.fit(x_train, y_train)
    clean_predictions = clean_pipeline.predict(x_valid)

    print("\n6. DATA LEAKAGE COMPARISON")
    print(
        "With leakage - accuracy:",
        round(accuracy_score(y_valid, leaky_predictions), 3),
    )
    print(
        "With leakage - churn F1:",
        round(f1_score(y_valid, leaky_predictions, zero_division=0), 3),
    )
    print(
        "Without leakage - accuracy:",
        round(accuracy_score(y_valid, clean_predictions), 3),
    )
    print(
        "Without leakage - churn F1:",
        round(f1_score(y_valid, clean_predictions, zero_division=0), 3),
    )


# ------------------------------------------------------------
# 9. TRAIN BASELINE AND INDIVIDUAL CLASSIFIERS
# ------------------------------------------------------------

def train_initial_models(x_train, x_valid, y_train, y_valid):
    print("\n7. BASELINE")

    baseline_output = np.zeros(len(y_valid), dtype=int)

    print("Accuracy:", round(accuracy_score(y_valid, baseline_output), 3))
    print(
        "Churn F1:",
        round(f1_score(y_valid, baseline_output, zero_division=0), 3),
    )

    logistic_pipe = Pipeline(
        steps=[
            ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    logistic_pipe.fit(x_train, y_train)
    logistic_output = logistic_pipe.predict(x_valid)

    print("\n8. LOGISTIC REGRESSION")
    print("Accuracy:", round(accuracy_score(y_valid, logistic_output), 3))
    print(
        "Precision:",
        round(precision_score(y_valid, logistic_output, zero_division=0), 3),
    )
    print(
        "Recall:",
        round(recall_score(y_valid, logistic_output, zero_division=0), 3),
    )
    print(
        "F1:",
        round(f1_score(y_valid, logistic_output, zero_division=0), 3),
    )

    tree_pipe = Pipeline(
        steps=[
            ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
            ("classifier", DecisionTreeClassifier(
                random_state=RANDOM_STATE
            )),
        ]
    )

    tree_pipe.fit(x_train, y_train)

    tree_train_output = tree_pipe.predict(x_train)
    tree_valid_output = tree_pipe.predict(x_valid)

    print("\n9. DECISION TREE")
    print(
        "Training accuracy:",
        round(accuracy_score(y_train, tree_train_output), 3),
    )
    print(
        "Validation F1:",
        round(f1_score(y_valid, tree_valid_output, zero_division=0), 3),
    )

    forest_pipe = Pipeline(
        steps=[
            ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    forest_pipe.fit(x_train, y_train)

    forest_train_output = forest_pipe.predict(x_train)
    forest_valid_output = forest_pipe.predict(x_valid)

    print("\nRANDOM FOREST")
    print(
        "Training accuracy:",
        round(accuracy_score(y_train, forest_train_output), 3),
    )
    print(
        "Validation F1:",
        round(f1_score(y_valid, forest_valid_output, zero_division=0), 3),
    )

    return logistic_pipe, tree_pipe, forest_pipe


# ------------------------------------------------------------
# 10. CHECK HOW TREE DEPTH AFFECTS PERFORMANCE
# ------------------------------------------------------------

def test_tree_depths(x_train, x_valid, y_train, y_valid):
    print("\n10. DECISION TREE DEPTH CHECK")

    for depth in range(1, 11):
        depth_model = Pipeline(
            steps=[
                ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=depth,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

        depth_model.fit(x_train, y_train)

        train_result = depth_model.predict(x_train)
        valid_result = depth_model.predict(x_valid)

        train_accuracy = accuracy_score(y_train, train_result)
        valid_f1 = f1_score(y_valid, valid_result, zero_division=0)

        print(
            f"Depth {depth:2d} | "
            f"Train accuracy: {train_accuracy:.3f} | "
            f"Validation F1: {valid_f1:.3f}"
        )


# ------------------------------------------------------------
# 11. CROSS-VALIDATION AND HYPERPARAMETER SEARCH
# ------------------------------------------------------------

def tune_models(x_train, y_train):
    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    logistic_pipeline = Pipeline(
        steps=[
            ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    logistic_parameters = {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    }

    logistic_search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid=logistic_parameters,
        scoring="f1",
        cv=folds,
        n_jobs=-1,
    )

    print("\n11. TUNING LOGISTIC REGRESSION")
    logistic_search.fit(x_train, y_train)

    print("Best Logistic parameters:", logistic_search.best_params_)
    print("Best Logistic CV F1:", round(logistic_search.best_score_, 3))

    forest_pipeline = Pipeline(
        steps=[
            ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
            (
                "classifier",
                RandomForestClassifier(random_state=RANDOM_STATE),
            ),
        ]
    )

    forest_parameters = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5],
    }

    forest_search = GridSearchCV(
        estimator=forest_pipeline,
        param_grid=forest_parameters,
        scoring="f1",
        cv=folds,
        n_jobs=-1,
    )

    print("\n12. TUNING RANDOM FOREST")
    forest_search.fit(x_train, y_train)

    print("Best Random Forest parameters:", forest_search.best_params_)
    print("Best Random Forest CV F1:", round(forest_search.best_score_, 3))

    return logistic_search.best_estimator_, forest_search.best_estimator_
# ------------------------------------------------------------
# 11. CROSS-VALIDATION AND HYPERPARAMETER SEARCH
# ------------------------------------------------------------

def tune_models(x_train, y_train):
    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    logistic_pipeline = Pipeline(
        steps=[
            ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    logistic_parameters = {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    }

    logistic_search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid=logistic_parameters,
        scoring="f1",
        cv=folds,
        n_jobs=-1,
        return_train_score=True,
    )

    logistic_search.fit(x_train, y_train)

    print("\n11. LOGISTIC REGRESSION GRID SEARCH")
    print("Combinations:", len(logistic_search.cv_results_["params"]))
    print("Best settings:", logistic_search.best_params_)
    print("Best CV F1:", round(logistic_search.best_score_, 3))

    logistic_std = logistic_search.cv_results_["std_test_score"][
        logistic_search.best_index_
    ]

    print("CV F1 standard deviation:", round(logistic_std, 3))

    forest_pipeline = Pipeline(
        steps=[
            ("prepare", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)),
            (
                "classifier",
                RandomForestClassifier(random_state=RANDOM_STATE),
            ),
        ]
    )

    forest_parameters = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5],
    }

    forest_search = GridSearchCV(
        estimator=forest_pipeline,
        param_grid=forest_parameters,
        scoring="f1",
        cv=folds,
        n_jobs=-1,
        return_train_score=True,
    )

    forest_search.fit(x_train, y_train)

    print("\n12. RANDOM FOREST GRID SEARCH")
    print("Combinations:", len(forest_search.cv_results_["params"]))
    print(
        "Expected model fits:",
        len(forest_search.cv_results_["params"]) * 5,
    )
    print("Best settings:", forest_search.best_params_)
    print("Best CV F1:", round(forest_search.best_score_, 3))

    forest_std = forest_search.cv_results_["std_test_score"][
        forest_search.best_index_
    ]

    print("CV F1 standard deviation:", round(forest_std, 3))

    return logistic_search.best_estimator_, forest_search.best_estimator_


# ------------------------------------------------------------
# 12. CHOOSE A THRESHOLD USING THE BUSINESS COST
# ------------------------------------------------------------

def calculate_business_cost(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    ).ravel()

    total_cost = (
        fn * MISSED_CHURN_COST
        + fp * UNNECESSARY_OFFER_COST
    )

    return total_cost, tn, fp, fn, tp


def select_threshold(model, x_valid, y_valid):
    churn_probabilities = model.predict_proba(x_valid)[:, 1]
    threshold_rows = []

    for cutoff in np.arange(0.10, 0.901, 0.05):
        predicted_labels = (
            churn_probabilities >= cutoff
        ).astype(int)

        cost, tn, fp, fn, tp = calculate_business_cost(
            y_valid,
            predicted_labels,
        )

        threshold_rows.append(
            {
                "threshold": round(float(cutoff), 2),
                "cost": cost,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

    cost_table = pd.DataFrame(threshold_rows)

    print("\nThreshold comparison:")
    print(cost_table.to_string(index=False))

    best_row = cost_table.loc[cost_table["cost"].idxmin()]

    return float(best_row["threshold"]), int(best_row["cost"])


def choose_final_model(logistic_model, forest_model, x_valid, y_valid):
    logistic_cutoff, logistic_cost = select_threshold(
        logistic_model,
        x_valid,
        y_valid,
    )

    forest_cutoff, forest_cost = select_threshold(
        forest_model,
        x_valid,
        y_valid,
    )

    print("\n13. MODEL SELECTION USING VALIDATION COST")
    print("Logistic threshold:", logistic_cutoff)
    print("Logistic validation cost: INR", logistic_cost)
    print("Random Forest threshold:", forest_cutoff)
    print("Random Forest validation cost: INR", forest_cost)

    if forest_cost <= logistic_cost:
        selected_name = "Random Forest"
        selected_cutoff = forest_cutoff
        selected_cost = forest_cost
    else:
        selected_name = "Logistic Regression"
        selected_cutoff = logistic_cutoff
        selected_cost = logistic_cost

    print("Selected model:", selected_name)
    print("Selected threshold:", selected_cutoff)
    print("Selected validation cost: INR", selected_cost)

    model_results = {
        "Logistic Regression": {
            "model": logistic_model,
            "threshold": logistic_cutoff,
            "validation_cost": logistic_cost,
        },
        "Random Forest": {
            "model": forest_model,
            "threshold": forest_cutoff,
            "validation_cost": forest_cost,
        },
    }

    return model_results, selected_name


# ------------------------------------------------------------
# 13. FINAL TEST - HELD-OUT TEST SET
# ------------------------------------------------------------

def evaluate_model_on_test(model, cutoff, model_name, x_test, y_test):
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= cutoff).astype(int)

    cost, tn, fp, fn, tp = calculate_business_cost(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("\n" + "=" * 58)
    print("TEST RESULTS -", model_name.upper())
    print("Threshold selected on validation set:", cutoff)
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1:", round(f1, 3))
    print("Total business cost: INR", cost)

    no_action_cost = int(y_test.sum()) * MISSED_CHURN_COST

    offer_all_cost = (
        int((y_test == 0).sum()) * UNNECESSARY_OFFER_COST
    )

    print("No-action policy cost: INR", no_action_cost)
    print("Offer-everyone policy cost: INR", offer_all_cost)

    return {
        "probabilities": probabilities,
        "predictions": predictions,
        "cost": cost,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ------------------------------------------------------------
# 14. REVIEW IMPORTANT FEATURES
# ------------------------------------------------------------

def show_feature_insights(forest_model, logistic_model):
    print("\n15. RANDOM FOREST FEATURE IMPORTANCE")

    forest_preprocessor = forest_model.named_steps["prepare"]
    forest_classifier = forest_model.named_steps["classifier"]

    forest_feature_names = forest_preprocessor.get_feature_names_out()

    forest_importance = pd.DataFrame(
        {
            "feature": forest_feature_names,
            "importance": forest_classifier.feature_importances_,
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    print(forest_importance.head(5).to_string(index=False))

    print("\n16. LOGISTIC REGRESSION COEFFICIENTS")

    logistic_preprocessor = logistic_model.named_steps["prepare"]
    logistic_classifier = logistic_model.named_steps["classifier"]

    logistic_feature_names = logistic_preprocessor.get_feature_names_out()

    coefficient_table = pd.DataFrame(
        {
            "feature": logistic_feature_names,
            "coefficient": logistic_classifier.coef_[0],
        }
    )

    features_to_show = [
        "numeric__support_calls_90d",
        "numeric__tenure_months",
        "numeric__n_failed_6m",
    ]

    selected_rows = coefficient_table[
        coefficient_table["feature"].isin(features_to_show)
    ]

    if selected_rows.empty:
        print(
            "Selected coefficients were not found; "
            "showing the top weights."
        )

        print(
            coefficient_table.assign(
                absolute_weight=coefficient_table["coefficient"].abs()
            )
            .sort_values("absolute_weight", ascending=False)
            .head(10)
            .to_string(index=False)
        )
    else:
        print(selected_rows.to_string(index=False))


# ------------------------------------------------------------
# 15. SAVE THE MODEL AND PART C PREDICTION SCORES
# ------------------------------------------------------------

def save_model_and_scores(
    selected_model,
    selected_cutoff,
    test_probabilities,
    test_predictions,
    model_df,
    x_test,
    y_test,
):
    model_file = RESULTS_DIR / "churn_model.joblib"

    joblib.dump(selected_model, model_file)

    print("\n17. MODEL SAVED:", model_file)

    restored_model = joblib.load(model_file)

    restored_probabilities = restored_model.predict_proba(
        x_test
    )[:, 1]

    restored_predictions = (
        restored_probabilities >= selected_cutoff
    ).astype(int)

    print(
        "Predictions reproduced exactly:",
        np.array_equal(test_predictions, restored_predictions),
    )

    score_table = pd.DataFrame(
        {
            "subscriber_id": model_df.loc[
                x_test.index, "subscriber_id"
            ].values,
            "churn_probability": test_probabilities,
            "churned": y_test.values,
        }
    )

    scores_file = RESULTS_DIR / "test_scores.csv"

    score_table.to_csv(scores_file, index=False)

    print("\n18. TEST SCORES EXPORTED")
    print("Saved file:", scores_file)
    print("Number of rows:", len(score_table))
    print("Columns:", score_table.columns.tolist())

    return model_file, scores_file


# ------------------------------------------------------------
# 16. RUN THE COMPLETE PART B WORKFLOW
# ------------------------------------------------------------

def main():
    subscribers, recharges = load_project_data()

    inspect_churn_target(subscribers)

    recharge_features = build_recharge_features(recharges)

    combined_data = join_subscriber_and_recharge_data(
        subscribers,
        recharge_features,
    )

    model_data, x, y = prepare_model_data(combined_data)

    (
        x_train,
        x_valid,
        x_test,
        y_train,
        y_valid,
        y_test,
    ) = split_data(x, y)

    preprocessing = make_preprocessor(
        NUMBER_COLUMNS,
        CATEGORY_COLUMNS,
    )

    check_preprocessing(
        preprocessing,
        x_train,
        x_valid,
        model_data,
    )

    run_leakage_comparison(
        model_data,
        x_train,
        x_valid,
        y_train,
        y_valid,
    )

    train_initial_models(
        x_train,
        x_valid,
        y_train,
        y_valid,
    )

    test_tree_depths(
        x_train,
        x_valid,
        y_train,
        y_valid,
    )

    best_logistic, best_forest = tune_models(
        x_train,
        y_train,
    )

    # Select thresholds using validation data only.
    model_results, selected_name = choose_final_model(
        best_logistic,
        best_forest,
        x_valid,
        y_valid,
    )

    # Evaluate both tuned models on the held-out test set.
    test_results = {}

    for model_name, details in model_results.items():
        test_results[model_name] = evaluate_model_on_test(
            details["model"],
            details["threshold"],
            model_name,
            x_test,
            y_test,
        )

    selected_model = model_results[selected_name]["model"]
    selected_cutoff = model_results[selected_name]["threshold"]
    selected_test_results = test_results[selected_name]

    no_action_cost = int(y_test.sum()) * MISSED_CHURN_COST
    maximum_allowed_cost = 0.60 * no_action_cost

    print("\nSELECTED MODEL ACCEPTANCE CHECK")

    print(
        "Cost <= 60% of no-action cost:",
        selected_test_results["cost"] <= maximum_allowed_cost,
        f"(limit INR {maximum_allowed_cost:.0f})",
    )

    print(
        "Recall >= 0.55:",
        selected_test_results["recall"] >= 0.55,
    )

    print(
        "F1 >= 0.50:",
        selected_test_results["f1"] >= 0.50,
    )

    show_feature_insights(
        best_forest,
        best_logistic,
    )

    save_model_and_scores(
        selected_model,
        selected_cutoff,
        selected_test_results["probabilities"],
        selected_test_results["predictions"],
        model_data,
        x_test,
        y_test,
    )


if __name__ == "__main__":
    main()