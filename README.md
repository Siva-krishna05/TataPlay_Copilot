# Tata Play Subscriber Retention & Support Copilot

## Overview
A capstone repository with four connected parts. Part A turns the raw exports into a trusted SQLite database. Part B predicts April 2026 churn. Part C segments subscribers and ranks revenue at risk. Part D builds the language-model tools: ticket classifier, validated extraction, policy assistant and retention briefs. All data is synthetic and all money is in INR. Language-model calls go through the offline `mock_llm.py`.

## Reproduce
1. `python -m venv venv`
2. `.\venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/part_a_audit.py`
6. `python src/part_a_clean.py`
7. `python src/part_a_store.py`
8. `python src/part_a_queries.py`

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
| tenure_months | 0.082 | Customer subscription duration helps indentify difference in churn patterns between new and long-term subscribers. |
| n_success_6m | 0.079 | The number of successful recharges indicates customer recharge activity and engagement. |
| hd_hours_per_week | 0.067 | Higher HD usage may reflect stronger service engagement and help distinguish churn patters. |

**Logistic regression coefficients (scaled features):**

| Feature | Coefficient | Sign meaning | Business reading |
|---|---|---|---|
| tenure_months | -0.511 | lowers churn risk | Longer customer tenure is associated with lower churn probability. |
| support_calls_90d | 1.075 | raises churn risk | More support calls are associated with higher churn probability. |
| n_failed_6m | 0.211 | raises churn risk | More failed recharges are associated with higher churn probability. |

**Save and reload:** The model was saved to `outputs/churn_model.joblib` and reloaded. Predictions on the test set matched exactly.

**Test scores:** `outputs/test_scores.csv` has 480 rows with `subscriber_id`, `churn_probability` and `churned`.