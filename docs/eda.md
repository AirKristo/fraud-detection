# Exploratory data analysis

What the BAF Base data looks like before any modeling: 1,000,000 bank account
applications over eight months, 11,029 of them fraud (1.10%). Every figure and number
below comes from `notebooks/eda.py`:

```bash
python -m notebooks.eda
```

Missing-value codes are already converted to NaN (see
[decision 003](decisions/003-missing-values.md)). Fraud rates come with 95% Wilson
intervals.

## Summary

- **Fraud volume is steady; legitimate volume is not.** Between months 3 and 7,
  applications fell 36% while fraud cases rose 3%, so the fraud rate climbed from
  0.92% to 1.47%.
- **Missing values carry signal.** Applicants with no previous-address history are
  about 4.6 times as likely to be fraud as those with one.
- **No single feature gives the answer away.** The strongest feature on its own
  reaches a ROC-AUC of 0.666, so a model has to combine signals, and there is no sign
  of target leakage.
- **Fraud rates differ sharply by age.** The rate rises from 0.35% in the youngest age
  bucket to over 4% from bucket 70 up, and age is the second-strongest single feature.
- **The velocity features drift hard.** Four-week application velocity falls from 1.3
  training standard deviations above the training mean in month 0 to 2.8 below it in
  month 7.

## 1. Fraud rate and volume over time

![Fraud rate and volume by month](figures/01_fraud_rate_by_month.png)

| Month | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Applications | 132,440 | 127,620 | 136,979 | 150,936 | 127,691 | 119,323 | 108,168 | 96,843 |
| Frauds | 1,500 | 1,198 | 1,198 | 1,392 | 1,452 | 1,411 | 1,450 | 1,428 |
| Fraud rate | 1.13% | 0.94% | 0.87% | 0.92% | 1.14% | 1.18% | 1.34% | 1.47% |

The fraud rate dips to 0.87% in month 2, then climbs every month from month 3 on. The
climb starts inside the training months: month 4 (1.14%) already looks more like the
validation month (1.18%) than the training average (1.00%). Fraud cases stay between
about 1,200 and 1,500 a month, so most of the rise comes from falling legitimate
volume rather than more fraud.

The base rate of fraud changing over time is called prior shift. Its consequences for
calibration, PR-AUC, and recall at a review budget are in
[decision 002](decisions/002-time-split.md).

## 2. Missing values as a signal

![Fraud rate for missing vs present values](figures/02_missingness_vs_fraud.png)

| Column | Share missing | Fraud rate if missing | Fraud rate if present | Ratio |
|---|---|---|---|---|
| prev_address_months_count | 71.3% | 1.42% | 0.31% | 4.6× |
| intended_balcon_amount | 74.3% | 1.31% | 0.50% | 2.6× |
| bank_months_count | 25.4% | 1.63% | 0.92% | 1.8× |
| current_address_months_count | 0.43% | 0.33% | 1.11% | 0.3× |
| session_length_in_minutes | 0.20% | 0.89% | 1.10% | no clear difference |
| device_distinct_emails_8w | 0.04% | 1.11% | 1.10% | no clear difference |

For the first four columns, whether the value is missing predicts fraud, and the
intervals don't overlap. A missing current address points the other way, toward lower
risk. For the last two, the intervals overlap and too few values are missing to tell.

Filling these columns with a median and moving on would erase the strongest signal in
this table. The logistic regression baseline therefore gets missing-indicator columns
for the first four. XGBoost handles missing values natively.

## 3. Which features separate fraud on their own

![Univariate ROC-AUC by feature](figures/03_univariate_auc.png)

Each feature is used alone as a score, on its non-missing values. ROC-AUC suits this
screening job because it doesn't depend on the fraud rate and 0.5 always means no
signal. Models themselves are evaluated with PR-AUC.

- **Higher value → more fraud:** credit_risk_score (0.666), customer_age (0.656),
  proposed_credit_limit (0.639), income (0.636), current_address_months_count (0.633).
- **Lower value → more fraud:** date_of_birth_distinct_emails_4w (0.374),
  keep_alive_session (0.381), name_email_similarity (0.397), bank_branch_count_8w
  (0.411), phone_home_valid (0.417).
- **Little signal alone:** session_length_in_minutes (0.506), foreign_request (0.513),
  zip_count_4w (0.518).

No feature comes close to separating the classes alone. That argues against an
obvious leak (a feature that encodes the label), and it means the model's value will
come from combining many moderate signals.

## 4. Categorical features

![Fraud rate by category](figures/04_categorical_fraud_rates.png)

- **housing_status BA** covers 17% of applications and has a 3.75% fraud rate, 3.4
  times the average. BE is the lowest, at 0.34%.
- **device_os windows** has a 2.47% fraud rate, against 0.52% for linux.
- **payment_type AC** has 1.67%, against 0.53% for AA.
- **source TELEAPP** (7,048 applications) has 1.59%, against 1.10% for INTERNET.

Some levels are rare: payment_type AE (289 rows), housing_status BG (252) and BF
(1,669). Their intervals are wide, and a rare level can be missing from a given
month, so encoding must use a fixed list of levels rather than whatever appears in a
batch.

## 5. Protected attributes

![Fraud rate by age, income, and employment status](figures/05_protected_attributes.png)

- **Age:** the fraud rate rises with every age bucket, from 0.35% (bucket 10) to
  2.00% (50), 3.30% (60), and over 4% from 70 up. Applicants aged 50 and over have a
  2.34% fraud rate, against 0.83% for younger applicants: 2.8 times higher.
- **Income:** the rate rises from 0.58% in the lowest bucket (0.1) to 2.16% in the
  highest (0.9).
- **Employment status:** from 0.19% (CF) to 2.47% (CC).

Age is the second-strongest single feature, so a model will flag older applicants
more often. Because the true fraud rate differs this much between age groups, an
imperfect model can't be equally well calibrated in each group and also have equal
false positive and false negative rates across them. The fairness check in Week 5
reports false positive rate and recall by age group and discusses that trade-off.
Whether customer_age should be a model input at all gets its own decision at the
modeling stage. Dropping it would not necessarily remove its effect, because other
features can carry the same information.

## 6. Drift across months

![Monthly feature shift relative to the training months](figures/06_feature_shift_by_month.png)

Each cell is (month mean − training mean) / training standard deviation.

| Feature | Month 0 | Month 5 | Month 6 | Month 7 |
|---|---|---|---|---|
| velocity_4w | +1.29 | −1.45 | −1.69 | −2.81 |
| velocity_24h | +0.47 | −0.77 | −1.16 | −1.48 |
| velocity_6h | +0.34 | −0.54 | −0.80 | −0.92 |
| zip_count_4w | +0.41 | −0.29 | −0.41 | −0.70 |
| date_of_birth_distinct_emails_4w | +0.25 | −0.30 | −0.46 | −0.54 |
| credit_risk_score | −0.10 | +0.25 | +0.33 | +0.24 |
| income | +0.02 | +0.13 | +0.29 | +0.26 |

The top five features all count applications in a recent time window, and they fall
steadily as overall application volume falls. By month 7, average four-week velocity
sits 2.8 training standard deviations below the training mean, so much of the
production data lies at the edge of, or beyond, what the model saw in training. Tree
models don't extrapolate: every value below the training range is treated like the
lowest values seen.

credit_risk_score and income drift upward in the later months. Both go with higher
fraud rates, so part of the rising fraud rate may come from a change in who applies,
not only from falling legitimate volume.

This is a simple mean-shift view. The monitoring in Week 4 uses PSI and KS tests per
feature, and this figure shows it will have real drift to detect.

## Implications for modeling

| Finding | What it changes |
|---|---|
| Fraud rate rises from 1.00% (train) to 1.47% (month 7) | Calibration is checked on the test month, not assumed; recall at the review budget is reported next to its ceiling |
| Missingness predicts fraud in four columns | Missing-indicator columns for the logistic regression baseline |
| No feature is decisive alone; no leak found | The model must combine signals; an implausibly strong result would point to a bug |
| Rare categorical levels | Fixed level lists in encoding |
| Age strongly predicts fraud | The fairness check by age group is central; customer_age as an input gets its own decision |
| Velocity features drift beyond the training range | First targets for drift monitoring; a candidate retraining trigger |
| velocity_6h has 44 negative values, none of them fraud | Kept as they are (decision 003) |
