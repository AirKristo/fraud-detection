# 003 — Missing-value codes

**Problem:** Several numeric columns record "missing" as a number. Left in place,
a model reads -1 months at an address as a real, very short history, and summary
statistics and drift metrics are distorted.

**Evidence (audit of all 1,000,000 rows):**

| Column | Pattern | Rows | Share |
|---|---|---|---|
| intended_balcon_amount | any negative (−15.53 to 0) | 742,523 | 74.25% |
| prev_address_months_count | exactly −1 | 712,920 | 71.29% |
| bank_months_count | exactly −1 | 253,635 | 25.36% |
| current_address_months_count | exactly −1 | 4,254 | 0.43% |
| session_length_in_minutes | exactly −1 | 2,015 | 0.20% |
| device_distinct_emails_8w | exactly −1 | 359 | 0.04% |

Negative but **not** missing codes:
- **credit_risk_score:** 14,445 negative values on a continuous range down to −170.
  488 rows sit at exactly −1, in line with their neighbors (473 at −2, 524 at 0),
  so −1 is a real score, not a code.
- **velocity_6h:** 44 negative values (minimum −170.6). Impossible for an
  application-count velocity, but not a code; most likely noise from the dataset's
  privacy-preserving generation.

**device_fraud_count** is 0 in every row and is dropped.

**Options considered:**
- **Leave codes as numbers:** simplest, but wrong for linear models and statistics.
- **Blanket rule "−1 means missing" everywhere:** would erase 488 real credit scores.
- **Impute in the loader (median or zero):** puts a modeling choice in the data
  layer, and computed on all months it leaks information from evaluation months.
- **Per-column rules in the loader that convert codes to NaN only.**

**Decision:** per-column rules converting codes to NaN. Filling in missing values is
left to each model's pipeline, fit on training months only.

**Why:**
- XGBoost handles NaN natively by learning which branch missing values should take.
- Logistic regression gets imputation plus missing-indicator columns in Week 2, fit on
  the training months only.
- With two columns over 70% missing, *whether* a value is missing may itself carry
  signal. EDA checks the fraud rate for missing vs present values.

**Trade-offs accepted:**
- The rules are hard-coded from this audit. A new data source with a different code
  would pass through unless the schema validation catches it.
- velocity_6h's 44 negative values are kept as they are.

**What would change my mind:** EDA showing the negative velocity_6h values cluster in
fraud cases (then they are an artifact the model could exploit), or documentation
showing credit_risk_score uses −1 as a code.


**Update after EDA:**
- Missingness predicts fraud in four of the six columns (fraud rate if missing vs
  present): prev_address_months_count 1.42% vs 0.31%, intended_balcon_amount 1.31% vs
  0.50%, bank_months_count 1.63% vs 0.92%, current_address_months_count 0.33% vs
  1.11%. The logistic regression baseline gets missing-indicator columns for these
  four. session_length_in_minutes and device_distinct_emails_8w show no clear
  difference and get imputation only.
- The 44 negative velocity_6h values include no fraud cases (about 0.5 would be
  expected at the overall rate), so they don't cluster in fraud and stay as they are.
