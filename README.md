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
| What does a wrong prediction cost? | 1.False Negative (missed churner): 1,200rupees. 2.False Positive (unnecessary retention offer): 300rupees. |

Class balance: 514 of 2,400 subscribers churned (21.42%).