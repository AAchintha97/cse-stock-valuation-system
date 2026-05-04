"""
pipeline/feature_engine.py
==========================
Step 2  –  Feature Engineering

Pure computation — no model training, no randomness.
Produces three feature tables saved to data/ and returned as a dict.

price_features        — quarterly momentum, volatility, liquidity per stock/quarter
fundamental_features  — financial ratios from unified annual financials
valuation_metrics     — P/E, P/B, div yield + sector z-scores (for today's prices)
"""

import pandas as pd
import numpy as np
from pathlib import Path


def _safe_div(a, b):
    return np.where((b.notna()) & (b != 0), a / b, np.nan)


def _sector_zscore(df: pd.DataFrame, col: str, group: str = "sector") -> pd.Series:
    """Z-score within sector group. Returns NaN when fewer than 3 peers."""
    def _z(g):
        v = g.dropna()
        if len(v) < 3:
            return pd.Series(np.nan, index=g.index)
        return (g - v.median()) / (v.std() + 1e-9)
    return df.groupby(group)[col].transform(_z)


# ─── 2A. Price features ────────────────────────────────────────────────────────

def build_price_features(qdf: pd.DataFrame) -> pd.DataFrame:
    df = qdf.copy().sort_values(["symbol", "q_key"])

    # Momentum: previous quarter's 1Q return
    df["mom_1q"] = df.groupby("symbol")["return_1q"].shift(1)

    keep = [
        "matched_company_name", "symbol", "share_class", "sector",
        "year", "quarter", "q_key",
        "close_price", "change_pct",
        "mom_1q", "high_low_spread_pct", "log_turnover", "volume_pct_rank",
        "turnover", "share_volume", "trade_count",
        "return_1q", "return_2q", "return_3q", "return_4q",
    ]
    return df[[c for c in keep if c in df.columns]].copy()


# ─── 2B. Fundamental features ─────────────────────────────────────────────────

def build_fundamental_features(fin: pd.DataFrame) -> pd.DataFrame:
    df = fin.copy()
    # Within-year cross-sectional z-scores for key ratios
    for col in ["roe", "roa", "profit_margin", "debt_to_equity"]:
        if col in df.columns:
            df[f"{col}_yz"] = df.groupby("year")[col].transform(
                lambda g: (g - g.median()) / (g.std() + 1e-9)
            )
    return df.copy()


# ─── 2C. Valuation metrics ────────────────────────────────────────────────────

def build_valuation_metrics(
    trade_df: pd.DataFrame,
    fin_df:   pd.DataFrame,
    div_df:   pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per symbol (today's snapshot) with fundamental ratios + sector z-scores."""

    # Latest available year per company
    latest = (
        fin_df.sort_values(["symbol", "year"], ascending=[True, False])
              .groupby("symbol", as_index=False).first()
    )

    base_cols = ["company_name", "symbol", "sector", "close_price",
                 "turnover_lkr", "high_low_spread_pct", "gap_return_pct", "change_pct"]
    vm = trade_df[[c for c in base_cols if c in trade_df.columns]].copy()

    fin_pull = [c for c in [
        "symbol", "year", "eps", "nav_per_share", "dividend_per_share",
        "roe", "roa", "profit_margin", "debt_to_equity", "equity_ratio",
        "current_ratio", "eps_growth_yoy", "accruals", "has_not_found",
    ] if c in latest.columns]

    vm = vm.merge(latest[fin_pull], on="symbol", how="left")

    # Valuation ratios
    vm["pe_ratio"]     = _safe_div(vm["close_price"], vm["eps"])
    vm["pb_ratio"]     = _safe_div(vm["close_price"], vm["nav_per_share"])
    vm["div_yield_pct"]= _safe_div(vm["dividend_per_share"], vm["close_price"]) * 100

    # Winsorise for sector-median computation (outliers corrupt medians)
    vm["pe_ratio_clean"] = vm["pe_ratio"].where((vm["pe_ratio"] > 0) & (vm["pe_ratio"] < 200), np.nan)
    vm["pb_ratio_clean"] = vm["pb_ratio"].where((vm["pb_ratio"] > 0) & (vm["pb_ratio"] < 50),  np.nan)

    # Sector z-scores
    for raw, z in [
        ("pe_ratio_clean", "pe_zscore"),
        ("pb_ratio_clean", "pb_zscore"),
        ("roe",            "roe_zscore"),
        ("profit_margin",  "margin_zscore"),
        ("debt_to_equity", "de_zscore"),
    ]:
        if raw in vm.columns:
            vm[z] = _sector_zscore(vm, raw, "sector")

    # Data quality flag
    has_fin = vm["eps"].notna() | vm["nav_per_share"].notna()
    vm["data_quality"] = np.where(has_fin, "has_fundamentals", "price_only")

    return vm.copy()


# ─── Master builder ────────────────────────────────────────────────────────────

def build_all_features(
    qdf:      pd.DataFrame,
    fin_df:   pd.DataFrame,
    trade_df: pd.DataFrame,
    data_dir: str = "data",
) -> dict:
    pf = build_price_features(qdf)
    ff = build_fundamental_features(fin_df)
    vm = build_valuation_metrics(trade_df, fin_df)

    Path(data_dir).mkdir(exist_ok=True)
    pf.to_csv(Path(data_dir) / "price_features.csv",       index=False)
    ff.to_csv(Path(data_dir) / "fundamental_features.csv", index=False)
    vm.to_csv(Path(data_dir) / "valuation_metrics.csv",    index=False)

    print(f"  price_features:        {len(pf):,} rows")
    print(f"  fundamental_features:  {len(ff):,} rows")
    print(f"  valuation_metrics:     {len(vm):,} rows")

    return {"price_features": pf, "fundamental_features": ff, "valuation_metrics": vm}
