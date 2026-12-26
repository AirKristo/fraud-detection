# Application Fraud Detection

End-to-end fraud detection for online bank account applications: a calibrated
risk model, a threshold set by review capacity, a deployed scoring API, drift
monitoring that accounts for delayed labels, and gated champion/challenger
retraining.

> **Status:** in progress. Week 1 of 6: data pipeline and EDA.

## Data

[Bank Account Fraud (BAF) Dataset Suite](https://github.com/feedzai/bank-account-fraud)
(Jesus et al., NeurIPS 2022), Base variant: about 1M privacy-preserving synthetic
applications generated from a real bank's data, roughly 1% fraud, eight months
of history.

The dataset is licensed CC BY-NC-SA 4.0 and is **not** included in this repo.

Download it with:

```bash
python scripts/download_data.py
```

This saves `Base.csv` to `data/raw/`. If kagglehub asks you to log in, run
`python -c "import kagglehub; kagglehub.login()"` and paste a Kaggle API token.

Validate the file and print split sizes and missing-value rates:

```bash
python -m src.data.load
```

What the data looks like, with figures: [exploratory analysis](docs/eda.md).
Design decisions are recorded in [docs/decisions/](docs/decisions/).

## Setup

Requires Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Roadmap

- [x] Data pipeline: schema validation, missing-value handling, month-based split, EDA
- [ ] Models: logistic regression baseline, XGBoost, imbalance comparison, calibration
- [ ] Threshold selection from a review budget, with bootstrap confidence intervals
- [ ] FastAPI scoring service with prediction logging, in Docker
- [ ] AWS deployment, traffic replay, and a drift monitoring report
- [ ] Gated retraining with MLflow aliases, and a fairness evaluation
