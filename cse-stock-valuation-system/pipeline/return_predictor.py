"""
pipeline/return_predictor.py
============================
Model 2  –  12-Month Return Predictor

TRAINING MODE  (quarterly historical data with known forward returns)
  Target  : return_4q  (4-quarter total return = 12-month proxy)
  Method  : walk-forward expanding-window cross-validation
  Folds   : train Q1…Qn, test Q(n+1) — one fold per available quarter
  Metrics : IC (Spearman rank correlation), MAE, Hit Rate per fold

INFERENCE MODE  (today's trade summary — no future return known)
  If a trained model exists → apply it to today's feature matrix
  Otherwise              → heuristic percentile-rank composite score
  Output is always clearly labelled ("model" vs "heuristic")

MODEL CHOICES  (set via config["model"])
  "elasticnet"  → scikit-learn ElasticNet + StandardScaler  (always available)
  "lightgbm"    → LightGBM LGBMRegressor      (pip install lightgbm)
  "xgboost"     → XGBoost  XGBRegressor        (pip install xgboost)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from scipy.stats import spearmanr

# ── Features used by the predictor ────────────────────────────────────────────
FEATURE_COLS = [
    # Valuation
    "pe_ratio_clean", "pb_ratio_clean", "div_yield_pct",
    "pe_zscore", "pb_zscore",
    # Profitability / Quality
    "roe", "roa", "profit_margin", "equity_ratio",
    "roe_zscore", "margin_zscore",
    # Risk / Leverage
    "debt_to_equity", "de_zscore",
    # Price momentum / Liquidity
    "mom_1q", "high_low_spread_pct", "log_turnover", "volume_pct_rank",
    "change_pct",
    # Fair value signal
    "fv_gap_pct",
]


def _build_model(name: str):
    """Return (model_object, label_string)."""
    if name == "lightgbm":
        try:
            import lightgbm as lgb
            return lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.05, num_leaves=31,
                min_child_samples=5, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbose=-1
            ), "LightGBM"
        except ImportError:
            print("    ⚠  lightgbm not installed — falling back to ElasticNet")

    if name == "xgboost":
        try:
            import xgboost as xgb
            return xgb.XGBRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
            ), "XGBoost"
        except ImportError:
            print("    ⚠  xgboost not installed — falling back to ElasticNet")

    # Default: ElasticNet (scikit-learn — always available)
    return Pipeline([
        ("imp",    SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model",  ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=42)),
    ]), "ElasticNet"


def _build_panel(pf, vm, fv, fin) -> pd.DataFrame:
    """Merge all feature sources into one flat panel."""
    fv_slim  = fv[["symbol", "fv_gap_pct"]].drop_duplicates("symbol")
    fin_cols = [c for c in [
        "symbol", "roe", "roa", "profit_margin", "debt_to_equity",
        "equity_ratio", "eps_growth_yoy", "accruals",
        "roe_yz", "roa_yz", "profit_margin_yz", "debt_to_equity_yz",
    ] if c in fin.columns]
    fin_lat  = (fin.sort_values(["symbol","year"],ascending=[True,False])
                   .groupby("symbol", as_index=False).first())[fin_cols]

    panel = pf.merge(fin_lat, on="symbol", how="left")
    panel = panel.merge(fv_slim, on="symbol", how="left")

    # Also pull valuation z-scores from vm if available
    if vm is not None and not vm.empty:
        vm_extra = [c for c in ["symbol","pe_ratio_clean","pb_ratio_clean",
                                 "div_yield_pct","pe_zscore","pb_zscore",
                                 "de_zscore","margin_zscore"] if c in vm.columns]
        panel = panel.merge(vm[vm_extra].drop_duplicates("symbol"),
                            on="symbol", how="left")
    return panel


# ─── Walk-forward validation ───────────────────────────────────────────────────

def walk_forward_validation(pf, vm, fv, fin, config) -> dict:
    name          = config.get("model", "elasticnet")
    panel         = _build_panel(pf, vm, fv, fin)
    feats         = [c for c in FEATURE_COLS if c in panel.columns]
    all_qkeys     = sorted(panel["q_key"].unique())
    target_col    = "return_1q"   # 1-quarter ahead; switch to return_4q when 2+ years available
    results       = []
    best_model    = None

    for i in range(1, len(all_qkeys)):
        train_qks = all_qkeys[:i]
        test_qk   = all_qkeys[i]

        train = panel[panel["q_key"].isin(train_qks)].dropna(subset=[target_col])
        test  = panel[panel["q_key"] == test_qk].dropna(subset=[target_col])
        if len(train) < 10 or len(test) < 5:
            continue

        X_tr = train[feats].values
        y_tr = train[target_col].values
        X_te = test[feats].values
        y_te = test[target_col].values

        m, lbl = _build_model(name)
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_te)

        with np.errstate(invalid="ignore"):
            ic, _  = spearmanr(y_pred, y_te)
        mae       = float(np.mean(np.abs(y_pred - y_te)))
        hit_rate  = float(np.mean(np.sign(y_pred) == np.sign(y_te)))
        ic        = 0.0 if np.isnan(ic) else float(ic)

        results.append({
            "fold":       i,
            "test_qkey":  test_qk,
            "test_label": f"Q{test_qk%10} {test_qk//10}",
            "n_train":    len(train),
            "n_test":     len(test),
            "model":      lbl,
            "IC":         round(ic,       4),
            "MAE":        round(mae,      4),
            "hit_rate":   round(hit_rate, 4),
        })
        best_model = m
        print(f"    Fold {i}:  test={f'Q{test_qk%10} {test_qk//10}':8s}  "
              f"n_test={len(test):3d}  IC={ic:+.3f}  "
              f"MAE={mae:.4f}  Hit={hit_rate:.2%}")

    res_df    = pd.DataFrame(results) if results else pd.DataFrame()
    mean_ic   = res_df["IC"].mean()   if not res_df.empty else np.nan
    mean_mae  = res_df["MAE"].mean()  if not res_df.empty else np.nan
    mean_hit  = res_df["hit_rate"].mean() if not res_df.empty else np.nan
    print(f"  Walk-forward mean  IC={mean_ic:+.3f}  MAE={mean_mae:.4f}  Hit={mean_hit:.2%}")

    return {
        "model":       best_model,
        "model_label": lbl if results else "None",
        "feats_used":  feats,
        "results_df":  res_df,
        "mean_ic":     mean_ic,
        "mean_mae":    mean_mae,
        "mean_hit":    mean_hit,
    }


# ─── Inference on today's trade summary ───────────────────────────────────────

def run_inference(vm, fv, fin, wf_result, config) -> pd.DataFrame:
    model      = wf_result.get("model")
    feats_used = wf_result.get("feats_used", [])
    label      = wf_result.get("model_label", "heuristic")

    fv_slim = fv[["symbol", "fv_gap_pct"]].drop_duplicates("symbol")
    fin_cols = [c for c in [
        "symbol","roe","roa","profit_margin","debt_to_equity","equity_ratio",
        "eps_growth_yoy","accruals"
    ] if c in fin.columns]
    fin_lat = (fin.sort_values(["symbol","year"],ascending=[True,False])
                  .groupby("symbol",as_index=False).first())[fin_cols]

    X_df = vm.merge(fin_lat, on="symbol", how="left")
    X_df = X_df.merge(fv_slim, on="symbol", how="left")

    # Ensure all training features present (fill missing with NaN)
    for f in feats_used:
        if f not in X_df.columns:
            X_df[f] = np.nan

    if model is not None and feats_used:
        try:
            preds = model.predict(X_df[feats_used].values)
            mode  = "model"
        except Exception:
            model = None

    if model is None or not feats_used:
        # Heuristic percentile composite
        score = pd.Series(0.0, index=X_df.index)
        def add(col, w, asc=True):
            if col in X_df.columns and X_df[col].notna().sum() > 5:
                r = X_df[col].rank(pct=True, ascending=asc, na_option="keep").fillna(0.5)
                nonlocal score; score += w * r
        add("pe_ratio_clean",  0.15, asc=True)
        add("pb_ratio_clean",  0.10, asc=True)
        add("fv_gap_pct",      0.20, asc=False)
        add("roe",             0.15, asc=False)
        add("profit_margin",   0.10, asc=False)
        add("div_yield_pct",   0.10, asc=False)
        add("debt_to_equity",  0.10, asc=True)
        add("change_pct",      0.05, asc=False)
        add("roa",             0.05, asc=False)
        mn, mx = score.min(), score.max()
        score  = (score - mn) / (mx - mn + 1e-9) * 100
        preds  = (score / 100 * 45 - 15).values
        mode   = "heuristic"
        label  = "Heuristic"

    result = X_df[["company_name", "symbol", "sector", "close_price"]].copy()
    result["model_used"]           = label
    result["inference_mode"]       = mode
    result["predicted_return_pct"] = preds.round(2)
    result["target_price_12m"]     = (result["close_price"] * (1 + preds / 100)).round(2)

    print(f"  Predictions:           {len(result):,} stocks  mode={mode}  model={label}")
    return result
