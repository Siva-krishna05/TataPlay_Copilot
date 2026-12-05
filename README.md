# Tata Play Subscriber Retention & Support Copilot

## Overview
A capstone repository with four connected parts. Part A turns the raw exports into a trusted SQLite database. Part B predicts April 2026 churn. Part C segments subscribers and ranks revenue at risk. Part D builds the language-model tools: ticket classifier, validated extraction, policy assistant and retention briefs. All data is synthetic and all money is in INR. Language-model calls go through the offline `mock_llm.py`.

## Reproduce
1. `python -m venv venv`
2. `.\venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python mock_llm.py`
6. `python src/part_a_audit.py`
7. `python src/part_a_clean.py`
8. `python src/part_a_store.py`
9. `python src/part_a_queries.py`
10. `python src/part_b_churn.py`
11. `python src/part_c_segments.py`
12. `python src/llm_client.py`
13. `python src/part_d_classifier.py`
14. `python src/part_d_extraction.py`
15. `python src/part_d_rag.py`
16. `python src/features.py`
17. `python src/copilot.py`


## Part A

### Audit (raw exports)
| Table | Rows | Exact duplicates | Missing values |
|---|---|---|---|
| subscribers | 2,415 | 15 | age 99 (4.10%), payment_mode 116 (4.80%), next_cycle_recharge_inr 516 (21.37%) |
| recharges | 13,055 | 60 | none |

Other audit figures: 2,400 distinct subscriber_id; 6 ages outside 10 to 100; 22 raw city spellings; 6 raw auto_renew spellings; 12,995 distinct recharge_id; 366 amount_inr values that are not plain numbers; 6 raw status spellings; 10 recharge rows whose subscriber does not exist; 514 churned (21.42%).

### Cleaning rules and counts
- Removed 15 exact duplicate subscriber rows, leaving 2,400.
- Standardised city to seven cities: Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, Hyd to Hyderabad. Result: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
- Auto-renew mapped to Yes/No: No 1,355, Yes 1,045.
- Ages outside 10 to 100 set to missing: 6 values.
- Removed 60 exact duplicate recharge rows, then 10 rows whose subscriber does not exist, leaving 12,985.
- Status lower-cased: success 11,442, failed 1,422, pending 121.
- 364 text amounts rebuilt from the subscriber's monthly recharge.
- recharge_date parsed as a date.
- Successful recharge total: INR 6,457,573.

### No imputation in Part A
Missing values are left missing in Part A (age 104 and payment_mode 114 after cleaning). Imputation happens inside the Part B pipeline, fitted on training rows only, so no test row influences the fill values.

### Store and query
`data/tataplay.db` holds subscribers 2,400, recharges 12,985 and plans 6.

| Query | Result |
|---|---|
| Q1 Revenue by plan | Premium 1,471,199 / 860.35 / 339; Standard 1,323,622 / 492.60 / 559; Standard HD 1,283,471 / 645.61 / 407; Premium Plus 1,262,398 / 1,075.30 / 228; Basic 782,554 / 326.61 / 493; Basic Lite 334,329 / 224.83 / 298 (total, average, distinct subscribers) |
| Q2 Never recharged | 76 subscribers, 68 with tenure 0 |
| Q3 Rank-1 per city | Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 |
| Q4 Running total, TP00010 | 5 rows, final running total 2,490 |

**Q2 explanation:** 
INNER JOIN returns only subscribers who have matching recharge records in both tables, whereas LEFT JOIN keeps all subscribers, including those without a successful recharge. Since r.status = 'success' is included in the ON clause, the 76 subscribers without a successful recharge are identified using recharge_id IS NULL, including those who have only failed recharges; among them, 68 have tenure 0.

**Q3 explanation:** 
When two subscribers have the same total spending in a city, RANK and DENSE_RANK assign them the same top position and return multiple rows for rank 1, whereas ROW_NUMBER assigns a unique number to each subscriber, making it the better choice for selecting exactly one top spender per city.

## Part B

### 1. Frame the problem

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to offer a retention incentive to subscribers who are likely to churn. |
| Who acts on it, and what do they do differently? | The customer retention team identifies high risk subscribers and provides targeted retention offers. |
| What is the exact target column? | churned |
| Is the target a number, a category, or absent? | Binary numeric target (0=Stayer, 1=Churner). |
| What does a wrong prediction cost? | 1.False Negative (missed churner): INR 1,200. 2.False Positive (unnecessary retention offer): INR 300. |

Class balance: 514 of 2,400 subscribers churned (21.42%).

### 2. Modelling table, split, leakage

**Recharge features (as of 2026-03-31):** 
n_success_6m counts successful recharges in the previous six months, while n_failed_6m counts failed recharges during the same period. recency_days measures the number of days since the subscriber's most recent successful recharge as of 2026-03-31.

**Modelling table:** 
2,400 rows x 20 columns, with 76 subscribers missing recency (no successful recharge in the window).

**Split:**

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Train: Used to fit the model and learn patterns from subscriber data.

Validation: Used to compare models, tune hyperparameters and select the best classification threshold.

Test: Used only once after final model selection to evaluate performance on unseen data.

**Leakage:** The two leakage columns are:

1.closure_request_logged - Contains information about a closure request, which may only become available when the subscriber is already initiating churn.

2.next_cycle_recharge_inr - Contains future recharge information that is not available at the prediction time.

| Model | Accuracy | Churn F1 |
|---|---|---|
| With leakage | 0.983 | 0.961 |
| Without leakage | 0.823 | 0.514 |

The leaky model achieves artificially high performance because it uses information that would not be available when making real world prediction. Therefore, its scores cannot represent genuine predictive ability, and deploying it would result in unreliable expectations.

### 3. Preprocess

| Column type | Imputation | Scaling / encoding |
|---|---|---|
| Numeric (12 columns) | Median | StandardScaler |
| Categorical (4 columns) | Most frequent | OneHotEncoder (handle_unknown="ignore") |

Output columns after transformation: 31.

Imputation, scaling and encoding were fitted on training rows only. No validation or test row was used to fit any of them.

- Learned median age (training rows): 38.0
- Training scaler mean of tenure_months: 22.65
- Full-data mean of tenure_months: 22.46

The training mean differs from the full-data mean because the training set contains only 60% of the subscribers, while the full-data mean includes all subscribers, including validation and test rows.

### 4. Baselines and overfitting

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Majority (always stayer) | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision tree (unrestricted) | 1.000 (train) | - | - | 0.459 (validation) |
| Random forest (default) | 1.000 (train) | - | - | 0.514 (validation) |

Decision tree depth sweep (training accuracy and validation F1):

| max_depth | Train accuracy | Validation F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy keeps rising with depth because deeper trees learn increasingly complex patterns, including noise and specific training examples, leading to overfitting. Validation F1 peaks at depth 6 (0.545) and then falls, so I would choose max_depth=6 because it provides the best validation performance among the tested depths.

### 5. Tune with cross-validation

| Model | Best parameters | CV F1 (mean) | CV F1 (std) | Combinations / fits |
|---|---|---|---|---|
| Logistic regression | C = 100 | 0.507 | 0.035 | 5 / 25 |
| Random forest | max_depth = 8, max_features = 5, n_estimators = 100 | 0.439 | 0.061 | 45 / 225 |

-Consistency: Logistic regression is more consistent across folds because its standard deviation (0.035) is lower than Random Forest's (0.061)

-Why it matters: Lower variation across folds indicates more stable performance on different subsets of data, making the model's result more predictable and trustworthy.


### 6. Threshold by cost, test once

Validation cost by threshold (INR):

| Threshold | Logistic regression | Random forest |
|---|---|---|
| 0.10 | 65,400 | 76,800 |
| 0.15 | 61,200 | 63,600 |
| 0.20 | 56,400 | 55,800 |
| 0.25 | 60,600 | 54,300 |
| 0.30 | 61,500 | 53,100 |
| 0.35 | 62,400 | 58,800 |
| 0.40 | 63,900 | 58,200 |
| 0.45 | 66,600 | 66,000 |
| 0.50 | 72,300 | 75,600 |
| 0.55 | 75,300 | 89,700 |
| 0.60 | 79,500 | 100,500 |
| 0.65 | 80,400 | 107,100 |
| 0.70 | 85,800 | 109,200 |
| 0.75 | 88,500 | 118,800 |
| 0.80 | 91,800 | 122,400 |
| 0.85 | 98,400 | 122,400 |
| 0.90 | 109,200 | 123,600 |

Selected thresholds: logistic regression 0.20 (validation cost INR 56,400); random forest 0.30 (validation cost INR 53,100).

Test set (used once, after selection):

| Model | Recall | F1 | Cost (INR) |
|---|---|---|---|
| Random forest | 0.718 | 0.607 | 54,900 |
| Logistic regression | 0.835 | 0.591 | 51,000 |

No action costs INR 123,600. Offering everybody costs INR 113,100.

**Model selection and conclusion:**

I selected Random Forest with a threshold of 0.30 because it achieved the lowest validation cost of 53,100, compared with 56,400 for Logistic Regression. On the test set, Random Forest achieved a recall of 0.718, F1 score of 0.607 and business cost of 54,900. It passes all three acceptance criteria: cost below 74,160, recall above 0.55 and F1 above 0.50. Although logistic Regression achieved a lowest test cost of 51,000, I retained Random Forest because model selection must be based on validation results, not test results.

### 7. Explain, save, score

**Top 5 Random Forest features:**

| Feature | Importance | Business reading |
|---|---|---|
| support_calls_90d | 0.196 | More support calls may indicate customer dissatisfaction or unresolved issues, making it an important churn signal. |
| recency_days | 0.091 | More days since the last successful recharge may indicate reduced customer engagement. |
| tenure_months | 0.082 | Customer subscription duration helps identify difference in churn patterns between new and long-term subscribers. |
| n_success_6m | 0.079 | The number of successful recharges indicates customer recharge activity and engagement. |
| hd_hours_per_week | 0.067 | Higher HD usage may reflect stronger service engagement and help distinguish churn patterns. |

**Logistic regression coefficients (scaled features):**

| Feature | Coefficient | Sign meaning | Business reading |
|---|---|---|---|
| tenure_months | -0.511 | lowers churn risk | Longer customer tenure is associated with lower churn probability. |
| support_calls_90d | 1.075 | raises churn risk | More support calls are associated with higher churn probability. |
| n_failed_6m | 0.211 | raises churn risk | More failed recharges are associated with higher churn probability. |

**Save and reload:** The model was saved to `outputs/churn_model.joblib` and reloaded. Predictions on the test set matched exactly.

**Test scores:** `outputs/test_scores.csv` has 480 rows with `subscriber_id`, `churn_probability` and `churned`.

## Part C — Subscriber Segmentation and Revenue at Risk

### 1. K-Means Clustering

I used K-Means clustering to group 2,400 subscribers based on three features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

I applied `StandardScaler` before clustering because the features have different scales. I evaluated K values from 2 to 8 using inertia and silhouette scores.

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.22 | 0.4199 |
| 3 | 2812.96 | 0.3464 |
| 4 | 2193.93 | 0.3400 |
| 5 | 1781.09 | 0.3434 |
| 6 | 1502.48 | 0.3440 |
| 7 | 1292.83 | 0.3638 |
| 8 | 1191.42 | 0.3355 |

**Selected K = 4.**

I selected K=4 because the elbow curve shows diminishing improvements in inertia after this point. Although K=3 has a slightly higher silhouette score, K=4 provides four useful and interpretable subscriber groups. It also gives a practical balance between cluster separation and business understanding.

Inertia decreases as K increases because more clusters allow subscribers to be grouped closer to their respective centroids. K=2 has the highest silhouette score because it provides better overall cluster separation in this dataset, but it creates only two broad groups. Therefore, I considered the elbow curve, silhouette scores and business interpretability together before selecting K=4.

### 2. Segment Profiles and Business Interpretation

After fitting K-Means with K=4, I calculated the size, average tenure, average weekly viewing hours, average monthly recharge and churn rate for each segment.

| Segment ID | Segment Name | Subscribers | Avg Tenure | Avg Hours | Avg Recharge (INR) | Churn Rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Segment 0 | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | Segment 1 | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

**Business interpretation:**

- **Premium Subscribers:** Segment 2 has the highest average monthly recharge of INR 942.32 and the lowest churn rate of 10.62%.
- **At-Risk Subscribers:** Segment 3 has the highest churn rate of 32.78% and the lowest average tenure of 6.32 months. These subscribers need retention attention.
- **Segment 0:** Subscribers have lower viewing hours and the lowest average monthly recharge.
- **Segment 1:** Subscribers have longer tenure, moderate viewing hours and moderate recharge values.

| Segment ID | Segment Name | Recommended Action |
|---|---|---|
| 0 | Budget Low-Engagement | Offer affordable add-on packs and personalised content to improve engagement. |
| 1 | Loyal Moderate-Viewers | Recommend personalised content based on viewing preferences to maintain engagement. |
| 2 | Premium Subscribers | Provide loyalty rewards and exclusive premium benefits to retain high-value subscribers. |
| 3 | At-Risk Subscribers | Prioritise retention campaigns, personalised offers and follow-ups to reduce churn. |

**Note:** Cluster IDs are arbitrary labels assigned by K-Means and do not represent any ranking or order of subscriber importance.

### 3. Assigning a New Subscriber

I assigned a new subscriber with the following details:

- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: INR 520

I manually calculated the Euclidean distance between the scaled subscriber features and each K-Means cluster centroid.

| Cluster | Distance |
|---:|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

Cluster 3 has the smallest distance (0.1529), so the new subscriber belongs to the **At-Risk segment**. I also confirmed the assignment using the K-Means `predict()` method, which returned the same cluster.

### 4. Correlation and Multicollinearity

I calculated correlations among the four viewing-related features and identified all pairs with an absolute correlation greater than 0.9.

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |

**Business Interpretation:**

The viewing-related features show strong positive correlations, indicating that they contain overlapping information. This multicollinearity can make individual regression coefficients unstable, which is why I compared Linear Regression, Ridge and Lasso models.

### 5. Linear Regression, Ridge and Lasso

I predicted `next_cycle_recharge_inr` using subscribers who stayed.

- Eligible subscribers: 1,886
- Training rows: 1,508
- Testing rows: 378

I compared Linear Regression, Ridge Regression and Lasso Regression using cross-validation and test-set metrics.

| Model | Best Alpha | CV R² | CV Std | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.9941 | 0.0007 | 0.9930 | 20.16 | 24.70 |
| Ridge Regression | 0.01 | 0.9941 | 0.0007 | 0.9930 | 20.16 | 24.70 |
| Lasso Regression | 0.1 | 0.9941 | 0.0007 | 0.9930 | 20.11 | 24.65 |

All three models achieved a test R² of approximately 0.993, indicating strong predictive performance on the test data.

**Lasso feature selection:**

Lasso assigned zero coefficients to:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

Lasso applies a penalty that can shrink less useful coefficients to exactly zero. Since viewing-related features are highly correlated, some provide overlapping information. Lasso can retain one feature while removing another redundant feature, reducing model complexity. Tenure was also removed because it did not add enough predictive value after accounting for the other features.

### 6. Coefficient Stability: Linear Regression vs Ridge

I performed a stability experiment using five random 80% subsamples of the training data. I refitted the Linear Regression and Ridge pipelines on each subsample and compared the coefficient of `hours_watched_per_week`.

I used the population standard deviation (`np.std`, `ddof=0`).

| Model | Population Std of Hours Coefficient |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression | 0.8955 |

Ridge has a lower coefficient variation than Linear Regression. This indicates that Ridge produces more stable coefficients when features are correlated. Therefore, individual Linear Regression coefficients should be interpreted carefully in the presence of multicollinearity.

### 7. Revenue at Risk and Retention Priority

For the 480 test subscribers from Part B, I calculated revenue at risk using:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The predicted next-cycle recharge is intended to come from the best Ridge pipeline. I ranked the subscribers by revenue at risk and selected the top 15.

- Top 15 subscribers' combined revenue at risk: **INR 8,716.53**
- Actual churners among the top 15: **12**
- Required minimum: 9 churners
- Result: **Passed**

The priority list includes subscribers from different segments, including Premium and At-Risk subscribers. This helps the retention team identify subscribers with high potential revenue exposure.

**Important evaluation limitation:** This priority list is built from test-set subscribers whose actual churn outcomes are already known. It demonstrates the revenue-at-risk ranking method and is not a forward-looking evaluation of future churn.

### 8. Output Files

Part C generated the following output files:

- `outputs/segments.csv` — subscriber segment assignments for 2,400 subscribers.
- `outputs/retention_priority.csv` — the top 15 subscribers ranked by revenue at risk.
- `outputs/kmeans_metrics.csv` — K-Means inertia and silhouette metrics.
- `outputs/segment_profile.csv` — segment-level business profiles.
- `outputs/spend_model_metrics.csv` — regression model evaluation metrics.
- `outputs/correlation_matrix.csv` — feature correlation results.

**Part C status:** K-Means clustering, segment profiling, new-subscriber assignment, correlation analysis, regression comparison, Lasso feature selection, coefficient stability and revenue-at-risk ranking were executed successfully.

## Part D: Support Copilot

### 1. Reliable client (call_llm)

Settings: model `openai/gpt-4o-mini`; retries on 429 only, max 3, wait `0.05 × 2^n` seconds; 400, 401 and 404 raise an error at once; `LLM_MODE=live` switches the endpoint; no key in code.

| Demonstration | Expected | Result |
|---|---|---|
| No Authorization header | 401 | 401 |
| Wrong URL | 404 | 404 |
| max_tokens=3 | finish_reason "length" | finish_reason "length" |
| "What is my name?" memory test | Asha. | Asha. |
| 30 calls (33 total with retries) | 3 rate-limited responses | 3 rate-limited responses |

Retrying only on 429 is correct because rate limits are temporary, whereas 400, 401 and 404 errors require fixing the request, credentials or endpoint.

### 2. Prompts and classifier

| Prompt | Valid labels | Correct |
|---|---|---|
| Weak | 0 of 146 | n/a |
| Zero-shot | 123 of 146 | 123 (84.25%) |
| Few-shot | 142 of 146 | 142 (97.26%) |

Rate limits recovered: 18 per run.

For tickets mentioning two intents, use multi-label classification or an explicit priority rule to capture both the primary and secondary customer requests. Add representative mixed-intent examples to the few-shot dataset and evaluate the classifier against them.

Chain-of-thought prompting is worth its extra cost when tickets contain multiple issues, ambiguous wording or conflicting information that requires careful reasoning. For simple tickets with one clear intent, a short structured prompt is more efficient.

### 3. Validated extraction

Pydantic model `TicketRecord`: subscriber_id, category (billing, signal, plan_change, cancellation, other), urgency (integer 1 to 5), wants_refund (bool).

| Hand-made input | Expected | Field and error type |
|---|---|---|
| `"3"` | becomes 3 | urgency: integer coercion |
| `urgency=9` | fails | urgency: less_than_equal |
| `category="refund"` | fails | category: literal_error |

Retries: up to 2, with a `VALIDATION ERROR:` message. Tickets that still fail become `manual_review`.

| Outcome | Count |
|---|---|
| Valid first time | 118 |
| Valid after one retry | 28 |
| manual_review | 4 |

First-attempt failures: 32. Rate limits recovered: 23.

Manual review is safer than guessing a value because incorrect subscriber information or ticket categories could lead to inappropriate customer actions.

### 4. Policy assistant

Chunking: size 400, overlap 60. Store in ChromaDB, cosine distance. Evaluated on 16 questions (12 answerable, 4 unanswerable).

| Measure | Result |
|---|---|
| Chunks | 13 |
| Answerable questions with the correct file in top 3 | 12 of 12 |
| Answerable top-1 similarity range | 0.334 to 0.6366 |
| Unanswerable top-1 similarity values | 0.0694, -0.0466, 0.2954, 0.3037 |
| Chosen threshold / margin | 0.32 / approximately 0.03 |
| Keyword baseline | 9 of 12 |

Chunk size comparison (size 200, overlap 30): 25 chunks were created, and the correct fact appeared in the top 3 results for 8 of 12 answerable questions.

The threshold sits between the lowest answerable similarity (0.334) and the highest unanswerable similarity (0.3037), helping distinguish relevant questions from unanswerable ones. A margin of about 0.03 is a weakness because the similarity gap is narrow, making borderline questions difficult to classify reliably.

### 5. Retention briefs

Each of the 15 priority subscribers gets one JSON brief, checked with a `RetentionBrief` model and consistency checks.

Risk bands: High at 0.40 or more, Medium at 0.20 or more, otherwise Low.

| Risk band and facts | Offer |
|---|---|
| High, 3 or more failed recharges in six months | Auto-renew setup call and 7-day grace extension |
| High, otherwise, tenure 12 months or more | 15% loyalty discount on the next three recharges |
| High, otherwise | Free add-on pack for 2 months |
| Medium or Low | No retention offer |

| Check | Result |
|---|---|
| Briefs validated | 15 of 15 |
| Consistency checks passed | yes |
| Offer rule followed | 15 of 15 |

Consistency checks compare the generated subscriber ID, risk band, policy source and recommended action against the original subscriber facts and retention rules, catching inconsistent recommendations.

### Part D outputs

- `outputs/ticket_classification.csv`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

## Limitations and Next Steps

### 1. Synthetic Dataset
The project uses fictional subscriber data generated by `generate_data.py`, not real Tata Play customer records. Therefore, the model's performance may differ from real-world customer behaviour.

**Next Step:** Test the pipeline with real, anonymized subscriber data when available and evaluate whether the model generalizes to actual customer patterns.

### 2. Single Observation Window
The churn model uses a single observation window ending on March 31, 2026, to predict churn for April 2026. Customer behaviour and recharge patterns may change over time, so the model's performance may not remain consistent across different periods.

**Next Step:** Use data from multiple time periods and evaluate the model on later, unseen periods.

### 3. Deterministic Mock LLM
Part D uses the supplied deterministic `mock_llm.py` instead of a real language model. Its predefined responses help test prompts, validation, retries and retrieval, but do not represent the full behaviour of a real LLM.

**Next Step:** Evaluate the system with a real LLM in a controlled environment and add monitoring, security checks and response-quality evaluation.

### 4. Test-Set-Based Retention Priority
The retention priority list is generated using test-set subscribers whose actual churn outcomes are already known. It demonstrates the prioritization approach but is not a true forward-looking evaluation.

**Next Step:** Generate retention priorities for new subscribers whose future churn outcomes are unknown and evaluate the predictions when those outcomes become available.

### 5. Narrow RAG Rejection-Threshold Margin
The RAG assistant uses a similarity threshold of approximately 0.32. The gap between the lowest answerable similarity and the highest unanswerable similarity is narrow, so small changes in embedding scores may affect borderline decisions.

**Next Step:** Evaluate the retrieval system with more policy questions, recalibrate the rejection threshold and improve its reliability for borderline queries.