"""
pipeline/trade_loader.py
========================
Step 1C  –  Daily Trade Summary Loader

Reads the user-supplied trade-summary CSV (updated daily), normalises column
names, cleans numerics, computes derived price fields, and enriches with
sector classification from cse_sectors.csv.

The user replaces data/trade_summary.csv each trading day.
No code changes are needed — just update the file.
"""

import pandas as pd
import numpy as np
from pathlib import Path

ALIASES = {
    "Company Name":         "company_name",
    "Symbol":               "symbol",
    "Share Volume":         "share_volume",
    "Trade Volume":         "trade_volume",
    "Previous Close (Rs.)": "previous_close",
    "Open (Rs.)":           "open_price",
    "High (Rs.)":           "high_price",
    "Low (Rs.)":            "low_price",
    "**Last Trade (Rs.)":   "close_price",
    "Last Trade (Rs.)":     "close_price",
    "Change (Rs.)":         "change_rs",
    "Change (%)":           "change_pct",
}

NUM_COLS = [
    "share_volume", "trade_volume", "previous_close", "open_price",
    "high_price", "low_price", "close_price", "change_rs", "change_pct",
]


def _clean(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace("+", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan, "not_found": np.nan})
        .pipe(pd.to_numeric, errors="coerce")
    )


def load_trade_summary(data_dir: str = "data", trade_date: str = "") -> pd.DataFrame:
    path = Path(data_dir) / "trade_summary.csv"
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=ALIASES)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]   # handle dual close_price alias

    for c in NUM_COLS:
        if c in df.columns:
            df[c] = _clean(df[c])

    df["company_name"] = df["company_name"].astype(str).str.strip()
    df["symbol"]       = df["symbol"].astype(str).str.strip()
    if trade_date:
        df["trade_date"] = trade_date

    # Derived fields
    df["turnover_lkr"] = (df["close_price"] * df["share_volume"]).round(2)
    df["high_low_spread_pct"] = np.where(
        df["low_price"].notna() & (df["low_price"] > 0),
        ((df["high_price"] - df["low_price"]) / df["low_price"] * 100).round(4), np.nan
    )
    df["gap_return_pct"] = np.where(
        df["previous_close"].notna() & (df["previous_close"] > 0),
        ((df["open_price"] - df["previous_close"]) / df["previous_close"] * 100).round(4), np.nan
    )

    # Sector enrichment
    sec_path = Path(data_dir) / "cse_sectors.csv"
    sec = (pd.read_csv(sec_path)
             .rename(columns={"Symbol": "symbol", "Sector": "sector"})
             [["symbol", "sector"]]
             .drop_duplicates("symbol"))
    df = df.merge(sec, on="symbol", how="left")
    df["sector"] = df["sector"].fillna("Unknown")

    df = df.dropna(subset=["close_price"]).reset_index(drop=True)
    print(f"  Trade summary:         {len(df)} companies  date={trade_date or 'unset'}")
    return df
