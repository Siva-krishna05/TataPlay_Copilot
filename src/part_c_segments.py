
"""
PART C - SEGMENTS, SPEND MODEL AND REVENUE AT RISK

Inputs:
    data/clean/subscribers.csv
    outputs/test_scores.csv

Outputs:
    outputs/segments.csv
    outputs/retention_priority.csv
    outputs/kmeans_metrics.csv
    outputs/segment_profile.csv
    outputs/spend_model_metrics.csv
    outputs/correlation_matrix.csv

Run from the project root:
    python src/part_c.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SUBSCRIBER_FILE = ROOT / "data" / "clean" / "subscribers.csv"
TEST_SCORE_FILE = ROOT / "outputs" / "test_scores.csv"

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Choose K=4 based on the reference elbow, silhouette
# and the business interpretability of four groups.
CHOSEN_K = 4

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

TARGET = "next_cycle_recharge_inr"

ALPHAS = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]


# ============================================================
# 2. LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_data():
    """Load Part A subscribers and Part B test scores."""

    if not SUBSCRIBER_FILE.exists():
        raise FileNotFoundError(
            f"Missing Part A file: {SUBSCRIBER_FILE}"
        )

    if not TEST_SCORE_FILE.exists():
        raise FileNotFoundError(
            f"Missing Part B file: {TEST_SCORE_FILE}"
        )

    subscribers = pd.read_csv(SUBSCRIBER_FILE)
    test_scores = pd.read_csv(TEST_SCORE_FILE)

    required_subscriber_columns = (
        ["subscriber_id"]
        + CLUSTER_FEATURES
        + CORRELATION_FEATURES
        + SPEND_FEATURES
        + [TARGET, "churned"]
    )

    required_score_columns = [
        "subscriber_id",
        "churn_probability",
        "churned"
    ]

    missing_sub = [
        col for col in required_subscriber_columns
        if col not in subscribers.columns
    ]

    missing_scores = [
        col for col in required_score_columns
        if col not in test_scores.columns
    ]

    if missing_sub:
        raise ValueError(
            f"Missing subscriber columns: {missing_sub}"
        )

    if missing_scores:
        raise ValueError(
            f"Missing test score columns: {missing_scores}"
        )

    if subscribers["subscriber_id"].duplicated().any():
        raise ValueError(
            "Duplicate subscriber IDs found in clean data."
        )

    if test_scores["subscriber_id"].duplicated().any():
        raise ValueError(
            "Duplicate subscriber IDs found in test scores."
        )

    numeric_columns = list(
        dict.fromkeys(
            CLUSTER_FEATURES
            + CORRELATION_FEATURES
            + SPEND_FEATURES
            + [TARGET, "churned"]
        )
    )

    for col in numeric_columns:
        subscribers[col] = pd.to_numeric(
            subscribers[col], errors="coerce"
        )

    test_scores["churn_probability"] = pd.to_numeric(
        test_scores["churn_probability"], errors="coerce"
    )

    test_scores["churned"] = pd.to_numeric(
        test_scores["churned"], errors="coerce"
    )

    subscribers["churned"] = subscribers["churned"].astype(int)
    test_scores["churned"] = test_scores["churned"].astype(int)

    if len(subscribers) != 2400:
        raise ValueError(
            f"Expected 2400 subscribers, found {len(subscribers)}"
        )

    if len(test_scores) != 480:
        raise ValueError(
            f"Expected 480 test scores, found {len(test_scores)}"
        )

    if subscribers["subscriber_id"].nunique() != 2400:
        raise ValueError("Expected 2400 distinct subscriber IDs.")

    if not test_scores["churn_probability"].between(0, 1).all():
        raise ValueError("Invalid churn probabilities detected.")

    print("\n" + "=" * 65)
    print("PART C - INPUT DATA LOADED")
    print("=" * 65)

    print("Subscribers shape:", subscribers.shape)
    print("Test scores shape:", test_scores.shape)

    print("\nChurn distribution:")
    print(subscribers["churned"].value_counts())

    return subscribers, test_scores


# ============================================================
# 3. TASK 1 - K-MEANS CLUSTERING
# ============================================================

def perform_clustering(subscribers):
    """Scale three features, evaluate K=2 to 8 and fit K-means."""

    print("\n" + "=" * 65)
    print("TASK 1 - K-MEANS CLUSTERING")
    print("=" * 65)

    X = subscribers[CLUSTER_FEATURES].copy()

    if X.isna().any().any():
        raise ValueError(
            "Missing values found in clustering features. "
            "Check Part A data before clustering."
        )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    results = []

    print("\nK-MEANS EVALUATION")
    print("-" * 50)

    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_

        silhouette = silhouette_score(
            X_scaled,
            labels
        )

        results.append({
            "K": k,
            "inertia": inertia,
            "silhouette_score": silhouette
        })

        print(
            f"K={k} | "
            f"Inertia={inertia:.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(
        OUTPUT_DIR / "kmeans_metrics.csv",
        index=False
    )

    print("\nSelected K:", CHOSEN_K)

    # Fit final model using selected K.

    kmeans = KMeans(
        n_clusters=CHOSEN_K,
        random_state=RANDOM_STATE,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    subscribers = subscribers.copy()

    subscribers["segment_id"] = labels

    print("\nFinal K-means model fitted successfully.")

    return subscribers, scaler, kmeans, metrics_df


# ============================================================
# 4. TASK 2 - SEGMENT PROFILING AND NAMING
# ============================================================

def profile_segments(subscribers):
    """Profile clusters and identify Premium and At-Risk groups."""

    print("\n" + "=" * 65)
    print("TASK 2 - SEGMENT PROFILING")
    print("=" * 65)

    profile = (
        subscribers.groupby("segment_id")
        .agg(
            subscriber_count=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_monthly_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean")
        )
        .reset_index()
    )

    # Highest average recharge = Premium.
    premium_id = int(
        profile.loc[
            profile["mean_monthly_recharge"].idxmax(),
            "segment_id"
        ]
    )

    # Highest churn rate = At-Risk.
    risk_id = int(
        profile.loc[
            profile["churn_rate"].idxmax(),
            "segment_id"
        ]
    )

    segment_names = {}

    for segment_id in profile["segment_id"]:

        segment_id = int(segment_id)

        if segment_id == premium_id and segment_id == risk_id:
            name = "Premium At-Risk"

        elif segment_id == premium_id:
            name = "Premium"

        elif segment_id == risk_id:
            name = "At-Risk"

        else:
            name = f"Segment {segment_id}"

        segment_names[segment_id] = name

    subscribers["segment_name"] = (
        subscribers["segment_id"].map(segment_names)
    )

    profile["segment_name"] = (
        profile["segment_id"].map(segment_names)
    )

    # Format only for displaying and saving the profile.
    profile["churn_rate_percent"] = (
        profile["churn_rate"] * 100
    )

    profile.to_csv(
        OUTPUT_DIR / "segment_profile.csv",
        index=False
    )

    # Required segments.csv output.
    segments_output = subscribers[
        ["subscriber_id", "segment_id", "segment_name"]
    ].copy()

    segments_output.to_csv(
        OUTPUT_DIR / "segments.csv",
        index=False
    )

    print("\nSEGMENT PROFILE")
    print("-" * 65)

    print(
        profile[
            [
                "segment_id",
                "segment_name",
                "subscriber_count",
                "mean_tenure",
                "mean_hours",
                "mean_monthly_recharge",
                "churn_rate_percent"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nPremium segment ID:", premium_id)
    print("At-Risk segment ID:", risk_id)

    print("\nsegments.csv saved successfully.")

    return subscribers, profile, segment_names


# ============================================================
# 5. TASK 2 - NEW SUBSCRIBER MANUAL ASSIGNMENT
# ============================================================

def assign_new_subscriber(scaler, kmeans, segment_names):
    """Calculate centroid distances and verify a new assignment."""

    print("\n" + "=" * 65)
    print("NEW SUBSCRIBER ASSIGNMENT")
    print("=" * 65)

    new_subscriber = pd.DataFrame(
        [{
            "tenure_months": 4,
            "hours_watched_per_week": 15,
            "monthly_recharge_inr": 520
        }]
    )

    new_scaled = scaler.transform(
        new_subscriber[CLUSTER_FEATURES]
    )

    # Manual Euclidean distance to every centroid.
    distances = np.linalg.norm(
        kmeans.cluster_centers_ - new_scaled[0],
        axis=1
    )

    nearest_cluster = int(np.argmin(distances))

    predicted_cluster = int(
        kmeans.predict(new_scaled)[0]
    )

    print("\nNew subscriber details:")
    print(new_subscriber.to_string(index=False))

    print("\nDistance to every centroid:")

    for cluster_id, distance in enumerate(distances):

        print(
            f"Cluster {cluster_id}: {distance:.4f} "
            f"| {segment_names[cluster_id]}"
        )

    print("\nManual nearest cluster:", nearest_cluster)

    print("KMeans predict cluster:", predicted_cluster)

    print(
        "Assigned segment:",
        segment_names[predicted_cluster]
    )

    if nearest_cluster != predicted_cluster:
        raise AssertionError(
            "Manual assignment and KMeans prediction differ."
        )

    print("\nManual assignment verified successfully.")


# ============================================================
# 6. TASK 3 - CORRELATION AND MULTICOLLINEARITY
# ============================================================

def analyze_correlation(subscribers):
    """Calculate correlations and identify highly correlated pairs."""

    print("\n" + "=" * 65)
    print("TASK 3 - CORRELATION ANALYSIS")
    print("=" * 65)

    corr = subscribers[
        CORRELATION_FEATURES
    ].corr()

    corr.to_csv(
        OUTPUT_DIR / "correlation_matrix.csv"
    )

    print("\nCORRELATION MATRIX")
    print(corr.round(3))

    print("\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9")
    print("-" * 50)

    high_pairs = []

    for i in range(len(CORRELATION_FEATURES)):

        for j in range(i + 1, len(CORRELATION_FEATURES)):

            feature_1 = CORRELATION_FEATURES[i]
            feature_2 = CORRELATION_FEATURES[j]

            value = corr.loc[feature_1, feature_2]

            if abs(value) > 0.9:

                high_pairs.append({
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "correlation": value
                })

                print(
                    f"{feature_1} - {feature_2}: {value:.3f}"
                )

    return corr, high_pairs


# ============================================================
# 7. TASK 3 - PREPARE SPEND MODELLING DATA
# ============================================================

def prepare_spend_data(subscribers):
    """Use only stayed subscribers with known next-cycle recharge."""

    print("\n" + "=" * 65)
    print("SPEND MODEL DATA PREPARATION")
    print("=" * 65)

    # Churned subscribers have no next-cycle recharge target.
    spend_data = subscribers[
        (subscribers["churned"] == 0)
        & (subscribers[TARGET].notna())
    ].copy()

    X = spend_data[SPEND_FEATURES]

    y = spend_data[TARGET]

    if X.isna().any().any() or y.isna().any():
        raise ValueError(
            "Missing values detected in spend modelling data."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    print("Eligible subscribers:", len(spend_data))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# 8. TASK 3 - LINEAR, RIDGE AND LASSO REGRESSION
# ============================================================

def train_spend_models(X_train, X_test, y_train, y_test):
    """Train and compare Linear Regression, Ridge and Lasso."""

    print("\n" + "=" * 65)
    print("TASK 3 - SPEND PREDICTION MODELS")
    print("=" * 65)

    models = {}

    results = []

    # --------------------------------------------------------
    # LINEAR REGRESSION
    # --------------------------------------------------------

    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_cv = cross_val_score(
        linear_pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    linear_pipeline.fit(X_train, y_train)

    models["Linear Regression"] = linear_pipeline

    # --------------------------------------------------------
    # RIDGE REGRESSION
    # --------------------------------------------------------

    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ])

    ridge_search = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid={
            "model__alpha": ALPHAS
        },
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    ridge_search.fit(X_train, y_train)

    best_ridge = ridge_search.best_estimator_

    models["Ridge"] = best_ridge

    # --------------------------------------------------------
    # LASSO REGRESSION
    # --------------------------------------------------------

    lasso_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(max_iter=10000))
    ])

    lasso_search = GridSearchCV(
        estimator=lasso_pipeline,
        param_grid={
            "model__alpha": ALPHAS
        },
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    lasso_search.fit(X_train, y_train)

    best_lasso = lasso_search.best_estimator_

    models["Lasso"] = best_lasso

    # --------------------------------------------------------
    # MODEL EVALUATION
    # --------------------------------------------------------

    print("\nMODEL COMPARISON")
    print("-" * 75)

    for name, model in models.items():

        predictions = model.predict(X_test)

        test_r2 = r2_score(y_test, predictions)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        if name == "Linear Regression":

            best_alpha = "N/A"

            cv_r2 = linear_cv.mean()

            cv_std = linear_cv.std()

        elif name == "Ridge":

            best_alpha = ridge_search.best_params_[
                "model__alpha"
            ]

            cv_r2 = ridge_search.best_score_

            cv_std = ridge_search.cv_results_[
                "std_test_score"
            ][ridge_search.best_index_]

        else:

            best_alpha = lasso_search.best_params_[
                "model__alpha"
            ]

            cv_r2 = lasso_search.best_score_

            cv_std = lasso_search.cv_results_[
                "std_test_score"
            ][lasso_search.best_index_]

        results.append({
            "model": name,
            "best_alpha": best_alpha,
            "cv_r2": cv_r2,
            "cv_r2_std": cv_std,
            "test_r2": test_r2,
            "mae": mae,
            "rmse": rmse
        })

        print(f"\n{name}")
        print("Best alpha:", best_alpha)
        print(f"CV R2: {cv_r2:.4f}")
        print(f"CV R2 standard deviation: {cv_std:.4f}")
        print(f"Test R2: {test_r2:.4f}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")

    metrics = pd.DataFrame(results)

    metrics.to_csv(
        OUTPUT_DIR / "spend_model_metrics.csv",
        index=False
    )

    return models, metrics, best_ridge, best_lasso


# ============================================================
# 9. TASK 3 - LASSO FEATURE SELECTION
# ============================================================

def analyze_lasso(best_lasso):
    """Identify features whose Lasso coefficients are zero."""

    print("\n" + "=" * 65)
    print("LASSO FEATURE SELECTION")
    print("=" * 65)

    coefficients = best_lasso.named_steps[
        "model"
    ].coef_

    coef_table = pd.DataFrame({
        "feature": SPEND_FEATURES,
        "coefficient": coefficients
    })

    print("\nLASSO COEFFICIENTS")
    print(coef_table.round(5).to_string(index=False))

    zero_features = coef_table.loc[
        coef_table["coefficient"] == 0.0,
        "feature"
    ].tolist()

    print("\nFeatures removed by Lasso:")
    print(zero_features)

    return coef_table, zero_features


# ============================================================
# 10. TASK 3 - MODEL STABILITY EXPERIMENT
# ============================================================

def stability_experiment(X_train, y_train):
    """Compare coefficient stability across five 80% subsamples."""

    print("\n" + "=" * 65)
    print("STABILITY EXPERIMENT")
    print("=" * 65)

    linear_coefficients = []

    ridge_coefficients = []

    hours_index = SPEND_FEATURES.index(
        "hours_watched_per_week"
    )

    for seed in range(5):

        # Same sampling rule as the project brief.
        X_sample = X_train.sample(
            frac=0.8,
            random_state=seed
        )

        y_sample = y_train.loc[
            X_sample.index
        ]

        # Linear Regression.
        linear_model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ])

        linear_model.fit(
            X_sample,
            y_sample
        )

        linear_coef = linear_model.named_steps[
            "model"
        ].coef_[hours_index]

        linear_coefficients.append(linear_coef)

        # Ridge with alpha=30 for stability comparison.
        ridge_model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=30))
        ])

        ridge_model.fit(
            X_sample,
            y_sample
        )

        ridge_coef = ridge_model.named_steps[
            "model"
        ].coef_[hours_index]

        ridge_coefficients.append(ridge_coef)

        print(
            f"Seed {seed} | "
            f"Linear={linear_coef:.4f} | "
            f"Ridge={ridge_coef:.4f}"
        )

    linear_std = np.std(
        linear_coefficients,
        ddof=0
    )

    ridge_std = np.std(
        ridge_coefficients,
        ddof=0
    )

    print("\nPOPULATION STANDARD DEVIATION (ddof=0)")
    print(f"Linear Regression: {linear_std:.4f}")
    print(f"Ridge Regression: {ridge_std:.4f}")

    print("\nRidge coefficient stability:")
    print("Ridge has lower coefficient variation:",
          ridge_std < linear_std)

    return linear_std, ridge_std


# ============================================================
# 11. TASK 4 - REVENUE AT RISK
# ============================================================

def calculate_revenue_at_risk(
    subscribers,
    test_scores,
    segments,
    best_ridge
):
    """Predict next-cycle spend and rank the 480 test subscribers."""

    print("\n" + "=" * 65)
    print("TASK 4 - REVENUE AT RISK")
    print("=" * 65)

    # Keep only required subscriber features.
    subscriber_features = subscribers[
        ["subscriber_id"] + SPEND_FEATURES
    ].copy()

    # Combine Part B probabilities with subscriber features.
    priority_data = test_scores.merge(
        subscriber_features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    # Add Part C segment information.
    priority_data = priority_data.merge(
        segments[
            ["subscriber_id", "segment_name"]
        ],
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    if len(priority_data) != 480:
        raise ValueError(
            "Expected exactly 480 joined test subscribers."
        )

    if priority_data[SPEND_FEATURES].isna().any().any():
        raise ValueError(
            "Missing spend features found for test subscribers."
        )

    if priority_data["segment_name"].isna().any():
        raise ValueError(
            "Some test subscribers have no assigned segment."
        )

    # Predict next-cycle recharge for ALL test subscribers,
    # including subscribers whose churned label is 1.
    X_risk = priority_data[SPEND_FEATURES]

    predicted_recharge = best_ridge.predict(
        X_risk
    )

    priority_data["predicted_next_recharge_inr"] = (
        predicted_recharge
    )

    # Business formula from the project brief.
    priority_data["revenue_at_risk_inr"] = (
        priority_data["churn_probability"]
        * priority_data["predicted_next_recharge_inr"]
    )

    # Highest revenue at risk comes first.
    priority_data = priority_data.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )

    top_15 = priority_data.head(15).copy()

    required_columns = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]

    top_15 = top_15[required_columns]

    top_15.to_csv(
        OUTPUT_DIR / "retention_priority.csv",
        index=False
    )

    total_risk = top_15[
        "revenue_at_risk_inr"
    ].sum()

    actual_churners = int(
        top_15["churned"].sum()
    )

    print("\nTOP 15 REVENUE AT RISK")
    print("-" * 75)

    print(top_15.round(2).to_string(index=False))

    print("\nTotal revenue at risk:")
    print(f"INR {total_risk:,.2f}")

    print("\nActual churners among top 15:")
    print(f"{actual_churners} / 15")

    print("\nRequired minimum: 9 / 15")

    if actual_churners >= 9:
        print("CHECK: PASSED")
    else:
        print(
            "CHECK: NOT MET - investigate Part B probabilities "
            "and Part C model results. Do not manually change labels."
        )

    print("\nretention_priority.csv saved successfully.")

    return top_15, total_risk, actual_churners


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():
    """Run all four Part C tasks in the required order."""

    print("\n" + "=" * 65)
    print("TATA PLAY SUBSCRIBER RETENTION & SUPPORT COPILOT")
    print("PART C - COMPLETE EXECUTION")
    print("=" * 65)

    # Load Part A and Part B outputs.
    subscribers, test_scores = load_data()

    # Task 1: Clustering.
    subscribers, scaler, kmeans, kmeans_metrics = (
        perform_clustering(subscribers)
    )

    # Task 2: Segment profiles and names.
    subscribers, profile, segment_names = (
        profile_segments(subscribers)
    )

    # Task 2: Manual subscriber assignment.
    assign_new_subscriber(
        scaler,
        kmeans,
        segment_names
    )

    # Task 3(a): Correlation analysis.
    corr, high_pairs = analyze_correlation(
        subscribers
    )

    # Task 3(b): Spend modelling dataset.
    X_train, X_test, y_train, y_test = (
        prepare_spend_data(subscribers)
    )

    # Task 3(b): Train three regression models.
    models, model_metrics, best_ridge, best_lasso = (
        train_spend_models(
            X_train,
            X_test,
            y_train,
            y_test
        )
    )

    # Task 3(c): Lasso feature selection.
    coef_table, zero_features = analyze_lasso(
        best_lasso
    )

    # Task 3(d): Stability comparison.
    linear_std, ridge_std = stability_experiment(
        X_train,
        y_train
    )

    # Task 4: Revenue at risk.
    segments = subscribers[
        ["subscriber_id", "segment_id", "segment_name"]
    ].copy()

    top_15, total_risk, actual_churners = (
        calculate_revenue_at_risk(
            subscribers,
            test_scores,
            segments,
            best_ridge
        )
    )

    # Final summary.
    print("\n" + "=" * 65)
    print("PART C - EXECUTION COMPLETED")
    print("=" * 65)

    print("\nGenerated files:")

    output_files = [
        "segments.csv",
        "retention_priority.csv",
        "kmeans_metrics.csv",
        "segment_profile.csv",
        "spend_model_metrics.csv",
        "correlation_matrix.csv"
    ]

    for filename in output_files:
        print(f"outputs/{filename}")

    print("\nImportant results:")
    print("Selected K:", CHOSEN_K)
    print("Spend training rows:", len(X_train))
    print("Spend testing rows:", len(X_test))
    print("Ridge best alpha:",
          best_ridge.named_steps["model"].alpha)
    print("Lasso best alpha:",
          best_lasso.named_steps["model"].alpha)
    print("Linear coefficient std:", round(linear_std, 4))
    print("Ridge coefficient std:", round(ridge_std, 4))
    print("Top 15 revenue at risk: INR",
          round(total_risk, 2))
    print("Actual churners in top 15:", actual_churners)

    print("\nALL PART C TASKS EXECUTED.")


if __name__ == "__main__":
    main()
