"""
pipeline/price_unifier.py
=========================
Step 1B  –  Quarterly Price Unification

PROBLEMS SOLVED
---------------
1. N-share and X-share rows both KEPT — tagged with share_class column.
   Where two rows share the same symbol in the same quarter (ambiguous
   duplicates in raw data), the higher-price row is tagged primary, lower
   is tagged with suffix _X so both are retained and distinguishable.

2. Forward return computation using quarter-end close prices:
     return_1q  =  price(q+1) / price(q) − 1
     return_2q  =  price(q+2) / price(q) − 1
     return_3q  =  price(q+3) / price(q) − 1
     return_4q  =  price(q+4) / price(q) − 1   ← 12-month ML target

3. Sector join from cse_sectors.csv.
   24 symbols not in the sector file → sector = "Unknown".

OUTPUT
------
data/quarterly_prices_unified.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

QUARTER_ORDER = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4}


def _qkey(year: int, quarter: str) -> int:
    """Compact integer key: 20251 = 2025 Q1, 20254 = 2025 Q4."""
    return year * 10 + QUARTER_ORDER.get(quarter, 0)


def _next_q(year: int, quarter: str, steps: int = 1):
    q   = QUARTER_ORDER.get(quarter, 1)
    tot = (year - 2000) * 4 + (q - 1) + steps
    return 2000 + tot // 4, "Q" + str(tot % 4 + 1)


def _share_class(symbol: str) -> str:
    if not isinstance(symbol, str):
        return "N"
    parts = symbol.split(".")
    return parts[-1][0] if len(parts) > 1 and parts[-1] else "N"


def run_price_unifier(data_dir: str = "data") -> pd.DataFrame:
    qpath = Path(data_dir) / "quarterly_prices_raw.csv"
    spath = Path(data_dir) / "cse_sectors.csv"

    df  = pd.read_csv(qpath).dropna(subset=["symbol"]).copy()
    sec = pd.read_csv(spath).rename(columns={"Symbol": "symbol", "Sector": "sector"})
    sec = sec[["symbol", "sector"]].drop_duplicates("symbol")

    print(f"  Raw quarterly rows:    {len(df)}")

    # Tag share class from symbol suffix
    df["share_class"] = df["symbol"].apply(_share_class)

    # Resolve ambiguous same-symbol/same-quarter duplicates
    dup_mask = df.duplicated(subset=["symbol", "year", "quarter"], keep=False)
    if dup_mask.sum() > 0:
        dup = df[dup_mask].sort_values(
            ["symbol", "year", "quarter", "stock_price"], ascending=[True, True, True, False]
        ).copy()
        rank = dup.groupby(["symbol", "year", "quarter"]).cumcount()
        # Secondary rows get symbol suffix _X so they remain unique
        dup.loc[rank > 0, "symbol"] = dup.loc[rank > 0, "symbol"] + "_X"
        dup.loc[rank > 0, "share_class"] = dup.loc[rank > 0, "share_class"] + "_secondary"
        df = pd.concat([df[~dup_mask], dup], ignore_index=True)

    # Quarter ordering key
    df["q_key"] = df.apply(lambda r: _qkey(int(r["year"]), r["quarter"]), axis=1)
    df = df.sort_values(["symbol", "q_key"]).reset_index(drop=True)

    # Forward returns via pivot
    pivot = df.pivot_table(index="symbol", columns="q_key", values="stock_price", aggfunc="first")

    for steps, col in [(1, "return_1q"), (2, "return_2q"), (3, "return_3q"), (4, "return_4q")]:
        records = []
        for sym in pivot.index:
            row = pivot.loc[sym]
            for qk in row.index:
                p0 = row[qk]
                if pd.isna(p0) or p0 == 0:
                    records.append({"symbol": sym, "q_key": qk, col: np.nan})
                    continue
                yr = qk // 10
                q  = "Q" + str(qk % 10)
                ny, nq = _next_q(yr, q, steps)
                nqk = _qkey(ny, nq)
                pf  = row.get(nqk, np.nan)
                records.append({"symbol": sym, "q_key": qk,
                                 col: (pf / p0 - 1) if pd.notna(pf) else np.nan})
        ret_df = pd.DataFrame(records)
        df = df.merge(ret_df, on=["symbol", "q_key"], how="left")

    # Sector join
    df = df.merge(sec, on="symbol", how="left")
    df["sector"] = df["sector"].fillna("Unknown")

    # Rename for consistency
    df = df.rename(columns={
        "stock_price":   "close_price",
        "highest_price": "high_price",
        "lowest_price":  "low_price",
        "shares_volume": "share_volume",
        "trades":        "trade_count",
    })

    # Derived price features
    df["high_low_spread_pct"] = np.where(
        df["low_price"].notna() & (df["low_price"] > 0),
        (df["high_price"] - df["low_price"]) / df["low_price"] * 100, np.nan
    )
    df["log_turnover"]   = np.log1p(df["turnover"].clip(lower=0))
    df["volume_pct_rank"]= df.groupby(["year", "quarter"])["share_volume"].rank(pct=True)

    # Momentum: lagged 1-quarter past return
    df = df.sort_values(["symbol", "q_key"])
    df["mom_1q"] = df.groupby("symbol")["return_1q"].shift(1)

    out = Path(data_dir) / "quarterly_prices_unified.csv"
    df.to_csv(out, index=False)

    print(f"  Unified rows:          {len(df)}")
    print(f"  Symbols:               {df['symbol'].nunique()}")
    print(f"  return_1q available:   {df['return_1q'].notna().sum()}")
    print(f"  return_4q available:   {df['return_4q'].notna().sum()}  ← 12-month target")
    print(f"  Sector Unknown rows:   {(df['sector']=='Unknown').sum()}")
    print(f"  Saved → {out}")
    return df
