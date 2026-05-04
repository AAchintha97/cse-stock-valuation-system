# CSE Stock Valuation & 12-Month Return Prediction System

**Colombo Stock Exchange — Sector-Aware Investment Decision Support**

---

## Quick Start

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn scipy openpyxl

# 2. Optional (better ML model)
pip install lightgbm    # then set "model": "lightgbm" in main.py

# 3. Place your data files in data/
#    (see Data Files section below)

# 4. Run the full pipeline
python main.py

# 5. Print sector-by-sector ranked report + save sector CSVs
python sector_report.py
```

---

## Project Structure

```
cse_system/
├── main.py                        ← Run this every trading day
├── sector_report.py               ← Sector breakdown (run after main.py)
│
├── pipeline/
│   ├── financials_unifier.py      ← Step 1A: normalise annual financials
│   ├── price_unifier.py           ← Step 1B: clean quarterly prices, compute returns
│   ├── trade_loader.py            ← Step 1C: load daily trade summary
│   ├── feature_engine.py          ← Step 2:  compute all features & ratios
│   ├── fair_value.py              ← Model 1: sector-aware fair value estimation
│   ├── return_predictor.py        ← Model 2: 12-month return predictor + walk-forward CV
│   └── ranking_engine.py          ← Composite scoring + Excel report writer
│
├── data/                          ← Place your CSV files here
│   ├── quarterly_prices_raw.csv
│   ├── annual_financials_raw.csv
│   ├── trade_summary.csv          ← Replace this file every day
│   └── cse_sectors.csv
│
└── output/                        ← All results written here
    ├── CSE_Results.xlsx
    ├── daily_rankings.csv
    ├── predictions_12m.csv
    ├── fair_values.csv
    ├── walkforward_cv.csv
    └── sector_reports/
        ├── ALL_sectors_ranked.csv
        ├── Banks.csv
        ├── Capital_Goods.csv
        └── ...  (one CSV per sector)
```

---

## Data Files Required

| File | Source | Description |
|------|--------|-------------|
| `quarterly_prices_raw.csv` | `cse_quarter_stock_price_dataset_matched.csv` | Quarterly price history, 270 companies |
| `annual_financials_raw.csv` | `CSE_Dataset_-_annual_financials.csv` | Annual reports, 52 companies |
| `trade_summary.csv` | Daily CSE trade summary download | Today's prices — **replace daily** |
| `cse_sectors.csv` | `CSE_Dataset_-_CSE_Sector.csv` | Sector classification, 280 symbols |

---

## What Each Module Does

### `financials_unifier.py` — Annual Financials Unification
- Normalises **10 different unit formats** (LKR, Rs.'000, Rs Mn, etc.) → raw LKR
- Selects best basis per company per year: Consolidated > Group > Bank > Company
- Flags `not_found` / comma-formatted values
- Computes derived ratios: ROE, ROA, profit margin, D/E, accruals, EPS growth

### `price_unifier.py` — Quarterly Price Unification
- Keeps **both N-shares and X-shares** (tagged with `share_class`)
- Resolves ambiguous same-symbol duplicate rows
- Computes **1Q / 2Q / 3Q / 4Q forward returns** (training targets for ML)
- Joins sector classification from `cse_sectors.csv`

### `trade_loader.py` — Daily Trade Summary
- Handles column alias variants (e.g. `**Last Trade (Rs.)`)
- Computes turnover LKR, high-low spread %, gap return %
- Enriches with sector from master file

### `feature_engine.py` — Feature Engineering
- **Price features**: momentum, volatility, liquidity, volume rank
- **Fundamental features**: ratios + within-year z-scores
- **Valuation metrics**: P/E, P/B, dividend yield + **sector z-scores**
  - Sector z-score = how cheap/expensive relative to industry peers

### `fair_value.py` — Fair Value Estimator (Model 1)
- **Method A**: Fair Value = EPS × Sector Median P/E
- **Method B**: Fair Value = NAV × Sector Median P/B
- **Blended**: 50% × Method A + 50% × Method B (configurable)
- Falls back to CSE-calibrated defaults when fewer than 3 sector peers
- Outputs `fv_gap_pct`: positive = undervalued, negative = overvalued
- Covers all **20 CSE sectors** with individual target multiples

### `return_predictor.py` — 12-Month Return Predictor (Model 2)
- **Walk-forward validation**: train on Q1…Qn, test on Q(n+1)
- Reports IC (Spearman rank correlation), MAE, Hit Rate per fold
- **Inference on today's data**: applies trained model or heuristic
- Supports: ElasticNet (default), LightGBM, XGBoost

### `ranking_engine.py` — Composite Scoring & Report
```
Final Score = 0.35 × Predicted Return
            + 0.25 × Fair Value Gap
            + 0.20 × Quality  (ROE, ROA, margin, equity ratio)
            − 0.10 × Risk     (D/E, intraday spread)
            + 0.10 × Liquidity (daily LKR turnover)
```
- **BUY**: top 25% of scores
- **WATCH**: 40th–75th percentile
- **AVOID**: below 40th percentile
- Writes 7-sheet colour-coded Excel workbook

### `sector_report.py` — Sector-by-Sector Report
Within each sector, stocks are re-ranked by:
- 60% Fair Value Gap %
- 25% Target Price upside (LKR)
- 15% Risk Score (inverted — lower risk = better)

Prints colour-coded tables to terminal + saves CSVs.

---

## Configuration (main.py)

```python
CONFIG = {
    "trade_date":      "2025-05-02",   # ← update to today every day
    "model":           "elasticnet",   # "lightgbm" | "xgboost" | "elasticnet"
    "fv_weight_pe":    0.50,           # P/E weight in fair value blend
    "fv_weight_pb":    0.50,           # P/B weight in fair value blend
    "rank_w_return":   0.35,           # composite ranking weights
    "rank_w_fv_gap":   0.25,
    "rank_w_quality":  0.20,
    "rank_w_risk":     0.10,
    "rank_w_liquidity":0.10,
    "min_turnover":    500_000,        # LKR — stocks below get score penalty
}
```

---

## Known Limitations (Phase 1)

| Issue | Impact | Fix |
|-------|--------|-----|
| Financials only for 52 companies | Fair value N/A for 238 stocks | Add more annual report data |
| Single trading day (no price history) | No 5d/20d features or volatility | Build multi-day price database |
| Walk-forward uses 1Q returns (limited data) | IC ~0.05–0.17 only | More quarters = better IC |
| Sector = Unknown for 24 symbols | Sector z-scores use cross-Unknown group | Classify missing symbols |
| ElasticNet baseline only (server env) | Predictions are heuristic | `pip install lightgbm` locally |

---

## Daily Workflow

1. Download today's CSE trade summary
2. Save as `data/trade_summary.csv` (replacing yesterday's file)
3. Update `trade_date` in `main.py`
4. Run `python main.py`
5. Run `python sector_report.py`
6. Open `output/CSE_Results.xlsx` or check terminal output
