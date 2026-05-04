"""
pipeline/fair_value.py
======================
Model 1  –  Fair Value Estimator  (sector-aware)

Three methods per stock:
  A)  FV_PE     = EPS  × sector-median P/E
  B)  FV_PB     = NAV  × sector-median P/B
  C)  FV_Blended = w_PE × FV_PE + w_PB × FV_PB

Confidence flag:
  "high"      both PE and PB methods produced valid estimates
  "medium_pe" only PE available
  "medium_pb" only PB available
  "low"       neither available (price_only stocks)

fv_gap_pct = (FV_Blended − Close) / Close × 100
  positive → undervalued (price < fair value)
  negative → overvalued  (price > fair value)
"""

import pandas as pd
import numpy as np

# ── Fallback target multiples when < 3 sector peers have valid data ───────────
# Calibrated to CSE historical levels and regional emerging-market benchmarks.

SECTOR_PE = {
    "Banks":                                9.0,
    "Diversified Financials":               8.0,
    "Insurance":                           12.0,
    "Capital Goods":                       14.0,
    "Material":                            12.0,
    "Food, Beverage & Tobacco":            16.0,
    "Food & Staples Retailing":            18.0,
    "Consumer Services":                   20.0,
    "Consumer Durables & Apparel":         15.0,
    "Retailing":                           16.0,
    "Energy":                               9.0,
    "Utilities":                           11.0,
    "Telecommunication Services":          13.0,
    "Health Care Equipment & Services":    22.0,
    "Real Estate Management & Development":13.0,
    "Transportation":                      12.0,
    "Automobiles & Components":            14.0,
    "Household & Personal Products":       18.0,
    "Commercial & Professional Services":  15.0,
    "Software & Services":                 25.0,
    "Unknown":                             14.0,
}

SECTOR_PB = {
    "Banks":                                1.1,
    "Diversified Financials":               0.9,
    "Insurance":                            1.5,
    "Capital Goods":                        1.4,
    "Material":                             1.2,
    "Food, Beverage & Tobacco":             2.0,
    "Food & Staples Retailing":             2.2,
    "Consumer Services":                    1.8,
    "Consumer Durables & Apparel":          1.6,
    "Retailing":                            1.7,
    "Energy":                               1.1,
    "Utilities":                            1.0,
    "Telecommunication Services":           2.5,
    "Health Care Equipment & Services":     3.0,
    "Real Estate Management & Development": 0.8,
    "Transportation":                       1.2,
    "Automobiles & Components":             1.3,
    "Household & Personal Products":        2.0,
    "Commercial & Professional Services":   1.5,
    "Software & Services":                  4.0,
    "Unknown":                              1.4,
}


def _sector_medians(vm: pd.DataFrame) -> tuple[dict, dict]:
    pe_map, pb_map = {}, {}
    for s in vm["sector"].dropna().unique():
        grp = vm[vm["sector"] == s]
        valid_pe = grp.loc[grp["pe_ratio_clean"].notna() & (grp["pe_ratio_clean"] > 0), "pe_ratio_clean"]
        valid_pb = grp.loc[grp["pb_ratio_clean"].notna() & (grp["pb_ratio_clean"] > 0), "pb_ratio_clean"]
        pe_map[s] = float(valid_pe.median()) if len(valid_pe) >= 3 else SECTOR_PE.get(s, 14.0)
        pb_map[s] = float(valid_pb.median()) if len(valid_pb) >= 3 else SECTOR_PB.get(s, 1.4)
    return pe_map, pb_map


def run_fair_value_model(vm: pd.DataFrame, config: dict) -> pd.DataFrame:
    w_pe = config.get("fv_weight_pe", 0.50)
    w_pb = config.get("fv_weight_pb", 0.50)

    pe_map, pb_map = _sector_medians(vm)
    rows = []

    for _, r in vm.iterrows():
        s     = str(r.get("sector", "Unknown") or "Unknown")
        t_pe  = pe_map.get(s, SECTOR_PE.get(s, 14.0))
        t_pb  = pb_map.get(s, SECTOR_PB.get(s, 1.4))
        eps   = r.get("eps")
        nav   = r.get("nav_per_share")
        close = r.get("close_price")

        fv_pe = eps * t_pe if (pd.notna(eps)  and eps  > 0) else np.nan
        fv_pb = nav * t_pb if (pd.notna(nav)  and nav  > 0) else np.nan

        if pd.notna(fv_pe) and pd.notna(fv_pb):
            fv = w_pe * fv_pe + w_pb * fv_pb;  conf = "high"
        elif pd.notna(fv_pe):
            fv = fv_pe;                          conf = "medium_pe"
        elif pd.notna(fv_pb):
            fv = fv_pb;                          conf = "medium_pb"
        else:
            fv = np.nan;                         conf = "low"

        if pd.notna(fv) and pd.notna(close) and close > 0:
            gap = round((fv - close) / close * 100, 2)
        else:
            gap = np.nan

        rows.append({
            "company_name":  r.get("company_name"),
            "symbol":        r.get("symbol"),
            "sector":        s,
            "close_price":   close,
            "eps":           eps,
            "nav_per_share": nav,
            "target_pe":     round(t_pe, 2),
            "target_pb":     round(t_pb, 2),
            "fv_pe":         round(fv_pe, 2) if pd.notna(fv_pe) else np.nan,
            "fv_pb":         round(fv_pb, 2) if pd.notna(fv_pb) else np.nan,
            "fv_blended":    round(fv,    2) if pd.notna(fv)    else np.nan,
            "fv_gap_pct":    gap,
            "undervalued":   (gap > 0)        if pd.notna(gap)  else None,
            "confidence":    conf,
        })

    fv_df = pd.DataFrame(rows)
    n_v = fv_df["fv_blended"].notna().sum()
    n_u = (fv_df["undervalued"] == True).sum()
    print(f"  Fair values computed:  {n_v}  |  Undervalued: {n_u}")
    return fv_df
