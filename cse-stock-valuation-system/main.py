"""
CSE Stock Valuation & Return Prediction System
===============================================
Entry point.  Run once per trading day:

    python main.py

Then for the sector-by-sector ranked report:

    python sector_report.py

─────────────────────────────────────────────────
DATA FILES  (place in  data/ )
─────────────────────────────────────────────────
  quarterly_prices_raw.csv     cse_quarter_stock_price_dataset_matched.csv
  annual_financials_raw.csv    CSE_Dataset_-_annual_financials.csv
  trade_summary.csv            trade-summary.csv   ← replace every day
  cse_sectors.csv              CSE_Dataset_-_CSE_Sector.csv

─────────────────────────────────────────────────
OUTPUT FILES  (written to  output/ )
─────────────────────────────────────────────────
  CSE_Results.xlsx             7-sheet colour-coded Excel workbook
  daily_rankings.csv           all stocks ranked
  predictions_12m.csv          ML return predictions
  fair_values.csv              fair value estimates
  walkforward_cv.csv           walk-forward validation results
  price_features.csv           quarterly price feature panel
  fundamental_features.csv     annual financial ratios
  valuation_metrics.csv        P/E, P/B, z-scores (today's snapshot)

─────────────────────────────────────────────────
CONFIG  (edit below)
─────────────────────────────────────────────────
  trade_date  : set to today's date (YYYY-MM-DD)
  model       : "elasticnet" | "lightgbm" | "xgboost"
  fv_weight_* : fair value blending weights (must sum to 1.0)
  rank_w_*    : ranking composite weights  (must sum to 1.0)
  min_turnover: LKR daily turnover floor for liquidity filter
"""

from pathlib import Path
from pipeline.financials_unifier import run_financials_unifier
from pipeline.price_unifier      import run_price_unifier
from pipeline.trade_loader       import load_trade_summary
from pipeline.feature_engine     import build_all_features
from pipeline.fair_value         import run_fair_value_model
from pipeline.return_predictor   import walk_forward_validation, run_inference
from pipeline.ranking_engine     import run_ranking_engine, write_excel_report

# ─── Configuration ─────────────────────────────────────────────────────────────
CONFIG = {
    # Directories
    "data_dir":        "data",
    "output_dir":      "output",

    # Date of today's trade summary  (update daily)
    "trade_date":      "2025-05-02",

    # Fair value blending weights (sum must equal 1.0)
    "fv_weight_pe":    0.50,
    "fv_weight_pb":    0.50,

    # Composite ranking weights (sum must equal 1.0)
    "rank_w_return":   0.35,
    "rank_w_fv_gap":   0.25,
    "rank_w_quality":  0.20,
    "rank_w_risk":     0.10,
    "rank_w_liquidity":0.10,

    # Minimum daily LKR turnover — stocks below this get score penalty
    "min_turnover":    500_000,

    # ML model: "elasticnet" (default) | "lightgbm" | "xgboost"
    # Install lightgbm: pip install lightgbm
    # Install xgboost:  pip install xgboost
    "model":           "elasticnet",
}


def main():
    print("\n" + "═" * 62)
    print("  CSE Valuation & 12-Month Return Prediction System")
    print("═" * 62)

    Path(CONFIG["output_dir"]).mkdir(exist_ok=True)

    # ── Step 1A: Unify annual financials ─────────────────────────────────────
    print("\n[1A] Unifying annual financials …")
    fin_unified, _ = run_financials_unifier(CONFIG["data_dir"])

    # ── Step 1B: Unify quarterly price history ────────────────────────────────
    print("\n[1B] Unifying quarterly prices …")
    qdf_unified = run_price_unifier(CONFIG["data_dir"])

    # ── Step 1C: Load today's trade summary ───────────────────────────────────
    print("\n[1C] Loading daily trade summary …")
    trade_df = load_trade_summary(CONFIG["data_dir"], CONFIG["trade_date"])

    # ── Step 2: Feature engineering ───────────────────────────────────────────
    print("\n[2]  Engineering features …")
    features = build_all_features(qdf_unified, fin_unified, trade_df, CONFIG["data_dir"])

    # ── Step 3A: Fair value estimation ───────────────────────────────────────
    print("\n[3A] Running Fair Value Estimator …")
    fair_values = run_fair_value_model(features["valuation_metrics"], CONFIG)

    # ── Step 3B: Walk-forward validation on quarterly history ─────────────────
    print("\n[3B] Walk-forward validation on quarterly data …")
    wf_results = walk_forward_validation(
        features["price_features"],
        features["valuation_metrics"],
        fair_values,
        features["fundamental_features"],
        CONFIG,
    )

    # ── Step 3C: Inference — score today's stocks ─────────────────────────────
    print("\n[3C] Scoring today's stocks …")
    predictions = run_inference(
        features["valuation_metrics"],
        fair_values,
        features["fundamental_features"],
        wf_results,
        CONFIG,
    )

    # ── Step 4: Composite ranking ────────────────────────────────────────────
    print("\n[4]  Running ranking engine …")
    rankings = run_ranking_engine(predictions, fair_values, features, CONFIG)

    # ── Step 5: Write reports ─────────────────────────────────────────────────
    print("\n[5]  Writing reports …")
    write_excel_report(
        data={},
        features=features,
        fair_values=fair_values,
        predictions=predictions,
        rankings=rankings,
        wf_results=wf_results,
        config=CONFIG,
    )

    print("\n✅  Done!")
    print(f"    Results → {CONFIG['output_dir']}/CSE_Results.xlsx")
    print(f"    Run  python sector_report.py  for sector-by-sector breakdown\n")


if __name__ == "__main__":
    main()
