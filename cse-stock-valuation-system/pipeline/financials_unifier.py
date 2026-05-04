"""
pipeline/financials_unifier.py
==============================
Step 1A  –  Annual Financials Unification

PROBLEMS SOLVED
---------------
1. Unit normalisation — 10 different unit strings all converted to raw LKR
       LKR / Rs. / Rs                    ×1
       LKR '000 / Rs '000 / Rs. '000
       Rs 000 / LKR 000                  ×1,000
       Sri Lanka Rupees million / Rs Mn  ×1,000,000

2. Basis priority — one row per (symbol, year) using:
       Consolidated > Group > Bank > Company
   Discarded rows saved to annual_financials_audit.csv

3. not_found / comma-formatted cells → NaN, flagged via has_not_found column

4. EPS, NAV per share, DPS — per-share figures, never scaled by unit multiplier

5. Derived ratios computed here: ROE, ROA, profit_margin, debt_to_equity,
   equity_ratio, current_ratio, eps_growth_yoy, accruals

OUTPUT
------
data/annual_financials_unified.csv   ← main table, all LKR raw rupees
data/annual_financials_audit.csv     ← discarded duplicate-basis rows
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ─── Constants ────────────────────────────────────────────────────────────────

UNIT_MULTIPLIER = {
    "LKR":                         1,
    "Rs.":                         1,
    "Rs":                          1,
    "LKR '000":                    1_000,
    "Rs '000":                     1_000,
    "Rs. '000":                    1_000,
    "Rs 000":                      1_000,
    "LKR 000":                     1_000,
    "Sri Lanka Rupees million":    1_000_000,
    "Rs Mn":                       1_000_000,
}

BASIS_PRIORITY = {"Company": 0, "Bank": 1, "Group": 2, "Consolidated": 3}

SCALE_COLS = [
    "revenue", "net_profit", "total_assets", "total_equity",
    "cash_and_cash_equivalents", "borrowings", "operating_cash_flow",
]
PER_SHARE_COLS = ["eps", "nav_per_share", "dividend_per_share"]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _clean_value(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().replace(",", "")
    if s.lower() == "not_found" or s == "" or s == "-":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _safe_div(a, b):
    return np.where((b.notna()) & (b != 0), a / b, np.nan)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_financials_unifier(data_dir: str = "data"):
    """
    Returns
    -------
    unified : pd.DataFrame  — one row per (symbol, year), all values in LKR
    audit   : pd.DataFrame  — discarded lower-priority basis rows
    """
    path = Path(data_dir) / "annual_financials_raw.csv"
    raw  = pd.read_csv(path)
    df   = raw.copy()
    print(f"  Raw rows loaded:      {len(df)}")

    # 1. Flag not_found BEFORE cleaning (need original strings)
    df["has_not_found"] = False
    for col in SCALE_COLS:
        if col in raw.columns:
            mask = raw[col].astype(str).str.strip().str.lower() == "not_found"
            df["has_not_found"] = df["has_not_found"] | mask.values

    # 2. Clean all numeric columns
    for col in SCALE_COLS + PER_SHARE_COLS:
        if col in df.columns:
            df[col] = df[col].apply(_clean_value)

    # 3. Apply unit multiplier to scale columns only
    mult_map = df["unit"].astype(str).str.strip().map(UNIT_MULTIPLIER).fillna(1)
    for col in SCALE_COLS:
        if col in df.columns:
            df[col] = df[col] * mult_map

    # 4. Record original unit then mark as normalised
    df["unit_original"]  = df["unit"].astype(str).str.strip()
    df["unit_normalised"] = "LKR"

    # 5. Basis deduplication — keep highest priority row per (symbol, year)
    df["_bp"] = df["basis"].apply(lambda x: BASIS_PRIORITY.get(str(x).strip(), -1))
    df_s      = df.sort_values(["symbol", "year", "_bp"], ascending=[True, True, False])
    unified   = df_s.groupby(["symbol", "year"], as_index=False).first().copy()

    # Audit: rows that were discarded
    keep_idx = set(zip(unified["symbol"], unified["year"]))
    audit    = df_s[~df_s.apply(lambda r: (r["symbol"], r["year"]) in keep_idx, axis=1)].copy()
    audit["discard_reason"] = "lower_basis_priority"

    unified = unified.drop(columns=["_bp", "unit"], errors="ignore")

    # 6. Derived ratios
    unified["roe"]            = _safe_div(unified["net_profit"],  unified["total_equity"])
    unified["roa"]            = _safe_div(unified["net_profit"],  unified["total_assets"])
    unified["profit_margin"]  = _safe_div(unified["net_profit"],  unified["revenue"])
    unified["debt_to_equity"] = _safe_div(unified["borrowings"],  unified["total_equity"])
    unified["equity_ratio"]   = _safe_div(unified["total_equity"],unified["total_assets"])
    unified["current_ratio"]  = _safe_div(unified["cash_and_cash_equivalents"], unified["borrowings"])

    unified = unified.sort_values(["symbol", "year"])
    unified["eps_prev"]      = unified.groupby("symbol")["eps"].shift(1)
    unified["eps_growth_yoy"]= _safe_div(
        unified["eps"] - unified["eps_prev"], unified["eps_prev"].abs()
    )
    unified = unified.drop(columns=["eps_prev"])

    unified["accruals"] = _safe_div(
        unified["operating_cash_flow"] - unified["net_profit"],
        unified["total_assets"]
    )

    # 7. Save
    out   = Path(data_dir) / "annual_financials_unified.csv"
    audit_out = Path(data_dir) / "annual_financials_audit.csv"
    unified.to_csv(out, index=False)
    audit.to_csv(audit_out, index=False)

    print(f"  Unified rows:         {len(unified)}")
    print(f"  Discarded (basis dup):{len(audit)}")
    print(f"  has_not_found rows:   {unified['has_not_found'].sum()}")
    print(f"  nav_per_share NaN:    {unified['nav_per_share'].isna().sum()}")
    print(f"  Saved → {out}")
    return unified, audit
