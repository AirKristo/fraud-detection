# 001 — Dataset: BAF Base

**Problem:** The project needs a fraud dataset that supports a full production
story: features a real client would send to a scoring API, a rare positive class,
and enough time span for drift monitoring and retraining to mean something.

**Options considered:**
- **ULB credit card fraud (Kaggle):** the most common fraud benchmark, but its
  features are PCA components (V1–V28), so there is no real feature engineering or
  meaningful API schema, and it covers only two days, leaving nothing for drift
  monitoring to detect.
- **IEEE-CIS (Vesta) transaction fraud:** large and realistic, but many of its
  columns are masked or provider-engineered, and it is card transaction fraud rather
  than application fraud.
- **BAF Base (Feedzai, NeurIPS 2022):** about 1M bank account applications with
  roughly 1% fraud, named behavioral and device features, eight months of history,
  and protected attributes for a fairness check.
- **BAF Variants I–V:** the same setup with controlled biases injected. Useful for
  stress tests, but further from the original data distribution.

**Decision:** BAF Base.

**Why:**
- Named, interpretable features (application velocity, name/email similarity,
  device signals, address history) give the scoring API a realistic request schema.
- `month` (0–7) gives real temporal ordering, so the split can mirror production
  (train on the past, score the future) and drift monitoring has something to measure.
- Age, income, and employment status are included, so error rates can be compared
  across groups.
- Verified on download: 1,000,000 rows, 32 columns, 1.1% fraud,
  months 0 – 7.

**Trade-offs accepted:**
- The data was generated from a real bank's applications with privacy protections,
  so absolute metric values describe this benchmark, not a live system.
- The license (CC BY-NC-SA 4.0) allows non-commercial use but not redistribution, so
  the data is gitignored and fetched by `scripts/download_data.py`.

**What would change my mind:** EDA showing broken relationships from the data
generation (e.g. features with no plausible link to fraud dominating the signal), or
the project's focus moving to card transaction fraud.
