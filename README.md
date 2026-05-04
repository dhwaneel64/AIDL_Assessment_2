# README — XLK / QQQ Spread Convergence Predictor

**Author:** Dhwaneel Patel

**Student ID:** 5757171

**Module:** AI & Deep Learning (AIDL) — Individual Assessment 2

**Submission file (notebook):** `5757171_AIDL_A2.ipynb`

---

## ⚠ Note on Execution Environment

This notebook is intended to run on **Azure ML T4** and reproduces exactly on Azure and local CUDA hardware (RTX 3050 Ti). **Google Colab GPU sessions can produce different results** on the same code due to hardware-specific cuDNN kernel selection that PyTorch's deterministic flags cannot fully constrain across architectures. The qualitative findings (V1 overfitting, V4 target realignment, V5 balanced performance, V6 noise amplification) are invariant.

---
## How to Run

The notebook is fully self-contained. To execute:

1. Open `5757171_AIDL_A2.ipynb` in Azure ML.
2. Select kernel **Python 3.10 - AzureML** on a **Standard T4** compute instance.
3. Press **Run All**.

All required packages are installed by the package-install cell at the top of the notebook. The dataset is fetched programmatically from Yahoo Finance. No local files or external uploads are required.

Total runtime is approximately 8 to 12 minutes on Azure T4 (50 epochs maximum per model, six LSTM versions, with early stopping triggering before epoch 25 in V2 through V6).

---

## Project Structure

The notebook is organised in numbered steps:

- **Step 1 to 2:** Setup, package installation, data fetching, and exploratory data analysis (raw spread, ADF, Engle-Granger, ACF/PACF, Ornstein-Uhlenbeck, Jarque-Bera, volume diagnostics, 60-day vs 120-day rolling z-score comparison).
- **Step 3 to 5:** Feature engineering (seven engineered features), target variable construction (10-day horizon, |z| ≤ 0.5 threshold), and chronological train/test split.
- **Step 6:** Logistic regression baseline.
- **Step 7 to 12:** LSTM versions V1 through V6, each addressing a specific limitation of the previous version.
- **Step 13:** SHAP-based interpretability analysis on V5.
- **Step 14:** Three-way comparison of logistic regression, V4, and V5 on test-set metrics.

---

## Dataset

Daily OHLCV data for **XLK** (Technology Select Sector SPDR ETF) and **QQQ** (Invesco Nasdaq-100 ETF) covering **1 January 2018 to 31 December 2025**, fetched via the `yfinance` library (Aroussi, 2026; Apache License 2.0). Total of 2010 trading days after alignment.

- **Train:** 2018-04-03 to 2023-12-29 (1447 rows)
- **Test:** 2024-01-02 to 2025-12-30 (501 rows)

---

## Reproducibility

The notebook uses deterministic seeding (`RANDOM_SEED = 42`) with `torch.use_deterministic_algorithms`, `cudnn.deterministic = True`, `cudnn.benchmark = False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before any PyTorch imports.

Numbers reported in the accompanying critical reflection were generated on Azure ML T4 and reproduce on local hardware (RTX 3050 Ti). V1 and V2 may show approximately 1% accuracy drift across runs due to cuDNN LSTM kernel non-determinism that PyTorch's deterministic flags cannot fully constrain. V3 through V6 are bitwise reproducible.
