# 002 — Train / validation / test split by month

**Problem:** Choose how to split 1,000,000 applications into data for training,
tuning, and final evaluation so the offline numbers reflect how the model would
perform when deployed.

**Options considered:**
- **Random stratified split:** standard, but training would include applications
  from the same months as the test set. Fraud patterns change over time, so this
  lets the model learn from the "future" and overstates real performance.
- **The BAF paper's split (months 0–5 train, 6–7 test):** comparable with
  published results, but leaves no separate month for tuning, so early stopping,
  calibration, and threshold choice would have to use the test set.
- **Expanding-window evaluation across several months:** more stable estimates,
  but heavier than a first version needs.
- **Months 0–4 train, 5 validation, 6 test, 7 held back as "production."**

**Decision:** the last option.

| Split | Months | Rows | Frauds | Fraud rate |
|---|---|---|---|---|
| Train | 0–4 | 675,666 | 6,740 | 0.998% |
| Validation | 5 | 119,323 | 1,411 | 1.183% |
| Test | 6 | 108,168 | 1,450 | 1.341% |
| Production | 7 | 96,843 | 1,428 | 1.475% |

**Why:**
- Training only on earlier months mirrors deployment: fit on the past, score the future.
- A dedicated validation month absorbs every tuning decision (early stopping,
  calibration, threshold, imbalance comparison), so the test month is used exactly once.
- Month 7 is held back to replay through the deployed API, giving the monitoring real
  prediction logs, and later serves as the "newly labeled" data for the retraining gate.
- Each evaluation month has over 1,400 fraud cases, enough for stable PR-AUC
  estimates and bootstrap confidence intervals.

**Finding: fraud prevalence rises over time.** The fraud rate climbs from 1.00% in
training to 1.18%, 1.34%, and 1.48% in months 5, 6, and 7. Fraud counts stay roughly
flat while application volume falls. Three consequences:
- A model calibrated on month 5 will likely underestimate risk in months 6 and 7.
  Calibration is checked on the test month and reported as found.
- A random model's PR-AUC equals the fraud rate, so the no-skill baseline rises each
  month. Month-to-month comparisons use improvement over that baseline.
- At a 1% review budget, recall cannot exceed budget ÷ prevalence: 84.5% in month 5,
  74.6% in month 6, 67.8% in month 7. Recall at the budget is reported next to its
  ceiling.

**Trade-offs accepted:**
- Training covers five months instead of the paper's six, and the test month differs,
  so results use the paper's metric but are not directly comparable with its numbers.
- One validation month means the threshold may partly reflect that month's quirks,
  and the rising fraud rate makes this more likely.
- Application volume falls from 150,936 (month 3) to 96,843 (month 7). A review budget
  set as 1% of applications means about 1,190 reviews in month 5 but about 970 in
  month 7, so the budget must be stated as a share or as a fixed count, and the choice
  matters.

**What would change my mind:** if EDA or monitoring shows month 5 behaves unlike
months 6–7, or if results swing a lot between adjacent months. In that case,
expanding-window evaluation across several months becomes worth the extra work.
