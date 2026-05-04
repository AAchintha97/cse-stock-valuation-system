"""
sector_report.py
================
Sector-by-Sector Ranked Report

Run AFTER main.py has generated output/daily_rankings.csv.

Prints a formatted, colour-coded table for every CSE sector to the
terminal, then saves:
  output/sector_reports/ALL_sectors_ranked.csv   (all 290 stocks)
  output/sector_reports/sector_summary.csv       (one row per sector)
  output/sector_reports/<SectorName>.csv         (one CSV per sector)

Ranking within each sector uses:
  60%  Fair Value Gap %  (fv_gap_pct)   — how undervalued vs sector peers
  25%  Target Price upside (LKR)        — absolute LKR gain to target
  15%  Risk Score (inverted)            — lower risk = better rank

Usage:
    python sector_report.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ─── Config ───────────────────────────────────────────────────────────────────
RANKINGS_FILE = "output/daily_rankings.csv"
OUT_DIR       = Path("output/sector_reports")
TRADE_DATE    = "2025-05-02"   # updated automatically from rankings file if possible

# ─── ANSI colours (work in Windows Terminal, macOS Terminal, Linux) ────────────
GRN   = "\033[92m"; YLW = "\033[93m"; RED = "\033[91m"
CYN   = "\033[96m"; BLD = "\033[1m";  DIM = "\033[2m";  RST = "\033[0m"

SIG_COLOR  = {"BUY": GRN, "WATCH": YLW, "AVOID": RED}
SIG_DFONT  = {"BUY": "1B5E20", "WATCH": "F57F17", "AVOID": "B71C1C"}

# ─── Sector display names ──────────────────────────────────────────────────────
SECTOR_LABEL = {
    "Banks":                                "Banks",
    "Diversified Financials":               "Diversified Financials",
    "Insurance":                            "Insurance",
    "Capital Goods":                        "Capital Goods",
    "Material":                             "Materials",
    "Energy":                               "Energy",
    "Utilities":                            "Utilities",
    "Telecommunication Services":           "Telecom",
    "Food, Beverage & Tobacco":             "Food, Beverage & Tobacco",
    "Food & Staples Retailing":             "Food & Staples Retailing",
    "Consumer Services":                    "Consumer Services",
    "Consumer Durables & Apparel":          "Consumer Durables & Apparel",
    "Retailing":                            "Retailing",
    "Household & Personal Products":        "Household Products",
    "Health Care Equipment & Services":     "Health Care",
    "Real Estate Management & Development": "Real Estate",
    "Transportation":                       "Transportation",
    "Automobiles & Components":             "Automobiles",
    "Commercial & Professional Services":   "Commercial & Prof. Services",
    "Software & Services":                  "Software & Services",
    "Unknown":                              "Unclassified",
}

SECTOR_ORDER = [
    "Banks", "Diversified Financials", "Insurance",
    "Capital Goods", "Material", "Energy", "Utilities",
    "Telecommunication Services",
    "Food, Beverage & Tobacco", "Food & Staples Retailing",
    "Consumer Services", "Consumer Durables & Apparel",
    "Retailing", "Household & Personal Products",
    "Health Care Equipment & Services",
    "Real Estate Management & Development",
    "Transportation", "Automobiles & Components",
    "Commercial & Professional Services",
    "Software & Services", "Unknown",
]

# ─── Columns saved in CSV ──────────────────────────────────────────────────────
CSV_COLS = [
    "rank", "signal", "company_name", "symbol",
    "close_price", "fv_blended", "fv_gap_pct", "undervalued", "confidence",
    "target_price_12m", "predicted_return_pct",
    "quality_score", "risk_score", "liquidity_score", "final_score",
    "pe_ratio_clean", "pb_ratio_clean", "roe", "div_yield_pct",
    "debt_to_equity", "turnover_lkr", "data_quality",
]

W = 112   # terminal table width


# ─── Sector ranking ────────────────────────────────────────────────────────────

def sector_rank(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    def pct(col, asc=False):
        return d[col].rank(pct=True, ascending=asc, na_option="keep").fillna(0.5)

    upside = (d["target_price_12m"] - d["close_price"]).clip(lower=0)

    composite = (
        0.60 * pct("fv_gap_pct",   asc=False) +
        0.25 * upside.rank(pct=True, ascending=False, na_option="keep").fillna(0.5) +
        0.15 * pct("risk_score",   asc=True)
    )
    d["rank"] = composite.rank(ascending=False, method="min").astype(int)
    return d.sort_values("rank")


# ─── Terminal formatting ───────────────────────────────────────────────────────

def _fp(v, fmt="#,##0.00"):
    if pd.isna(v):
        return "       N/A"
    return f"{v:>10,.2f}"


def _fg(v):
    if pd.isna(v): return "      N/A"
    c = GRN if v > 0 else RED
    return f"{c}{v:+8.1f}%{RST}"


def _fs(v):
    if pd.isna(v): return "  N/A"
    return f"{v:>6.1f}"


def _sig(s):
    c = SIG_COLOR.get(str(s).upper(), "")
    return f"{c}{BLD}{str(s):5s}{RST}"


def print_sector_table(sector: str, df: pd.DataFrame):
    label = SECTOR_LABEL.get(sector, sector)
    b = (df["signal"] == "BUY").sum()
    w = (df["signal"] == "WATCH").sum()
    a = (df["signal"] == "AVOID").sum()

    print()
    print(f"{CYN}{BLD}{'═'*W}{RST}")
    print(f"{CYN}{BLD}  {label.upper():<40s}  {DIM}"
          f"({len(df)} companies  |  {GRN}BUY:{b}{RST}{DIM}  "
          f"{YLW}WATCH:{w}{RST}{DIM}  {RED}AVOID:{a}{RST}{DIM}){RST}")
    print(f"{CYN}{BLD}{'═'*W}{RST}")
    print(f"{BLD}  {'#':>3}  {'SIG':5}  {'COMPANY':<34}  {'SYMBOL':<13}"
          f"  {'CLOSE':>9}  {'FAIR VAL':>9}  {'FV GAP%':>9}"
          f"  {'TARGET 12M':>10}  {'RISK':>6}  {'SCORE':>6}{RST}")
    print(f"{DIM}{'─'*W}{RST}")

    for _, r in df.iterrows():
        company = str(r.get("company_name", ""))[:33]
        symbol  = str(r.get("symbol", ""))[:12]
        sig     = str(r.get("signal", ""))
        dim     = DIM if sig == "AVOID" else ""
        line = (
            f"  {dim}{int(r.get('rank',0)):>3}  {_sig(sig)}  "
            f"{company:<34}  {symbol:<13}  "
            f"{_fp(r.get('close_price'))}  {_fp(r.get('fv_blended'))}  "
            f"{_fg(r.get('fv_gap_pct'))}  {_fp(r.get('target_price_12m'))}"
            f"  {_fs(r.get('risk_score'))}  {_fs(r.get('final_score'))}{RST}"
        )
        print(line)
    print(f"{DIM}{'─'*W}{RST}")


def print_summary(summary_rows: list):
    print()
    print(f"{CYN}{BLD}{'═'*W}{RST}")
    print(f"{CYN}{BLD}  SECTOR SUMMARY{RST}")
    print(f"{CYN}{BLD}{'═'*W}{RST}")
    print(f"{BLD}  {'SECTOR':<35}  {'COs':>4}  {'BUY':>4}  {'WATCH':>5}  "
          f"{'AVOID':>5}  {'TOP PICK':<36}  {'AVG FV GAP':>10}{RST}")
    print(f"{DIM}{'─'*W}{RST}")
    for row in summary_rows:
        g    = row["avg_fv_gap"]
        gc   = GRN if (g is not None and g > 0) else RED
        gs   = f"{g:+.1f}%" if g is not None else "N/A"
        print(
            f"  {row['sector']:<35}  {row['companies']:>4}  "
            f"{GRN}{row['BUY']:>4}{RST}  {YLW}{row['WATCH']:>5}{RST}  "
            f"{RED}{row['AVOID']:>5}{RST}  {str(row['top_1'])[:35]:<36}  "
            f"{gc}{gs:>10}{RST}"
        )
    print(f"{DIM}{'─'*W}{RST}")


# ─── Main ──────────────────────────────────────────────────────────────────────

def run_sector_report():
    df = pd.read_csv(RANKINGS_FILE)

    # Try to get trade date from data
    td = TRADE_DATE
    if "trade_date" in df.columns:
        td = str(df["trade_date"].iloc[0])

    # Sector ordering
    in_data = df["sector"].unique().tolist()
    ordered = [s for s in SECTOR_ORDER if s in in_data]
    ordered += [s for s in in_data if s not in ordered]

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{BLD}{CYN}")
    print("  ╔══════════════════════════════════════════════════════╗")
    print("  ║   CSE SECTOR-WISE STOCK RANKING REPORT               ║")
    print(f"  ║   Date : {td:<46s}║")
    print(f"  ║   Universe : {len(df)} stocks  |  {len(ordered)} sectors{' '*(32-len(str(len(df)))-len(str(len(ordered))))}║")
    print("  ╚══════════════════════════════════════════════════════╝")
    print(f"{RST}")

    all_rows      = []
    summary_rows  = []

    for sector in ordered:
        sdf = df[df["sector"] == sector].copy()
        if sdf.empty:
            continue

        sdf = sector_rank(sdf)
        sdf["sector_label"] = SECTOR_LABEL.get(sector, sector)
        all_rows.append(sdf)

        print_sector_table(sector, sdf)

        # Save sector CSV
        safe = (sector.replace("/","_").replace(",","").replace(" ","_")
                      .replace("&","and").replace("'",""))
        avail = [c for c in CSV_COLS if c in sdf.columns]
        sdf[avail].to_csv(OUT_DIR / f"{safe}.csv", index=False)

        top3 = sdf.head(3)["company_name"].tolist()
        avg_gap = round(sdf["fv_gap_pct"].mean(), 2) if sdf["fv_gap_pct"].notna().any() else None

        summary_rows.append({
            "sector":    SECTOR_LABEL.get(sector, sector),
            "companies": len(sdf),
            "BUY":       (sdf["signal"] == "BUY").sum(),
            "WATCH":     (sdf["signal"] == "WATCH").sum(),
            "AVOID":     (sdf["signal"] == "AVOID").sum(),
            "top_1":     top3[0] if len(top3) > 0 else "",
            "top_2":     top3[1] if len(top3) > 1 else "",
            "top_3":     top3[2] if len(top3) > 2 else "",
            "avg_fv_gap":avg_gap,
        })

    print_summary(summary_rows)

    # Save master + summary CSVs
    if all_rows:
        master      = pd.concat(all_rows, ignore_index=True)
        master_cols = ["sector"] + [c for c in ["rank"] + CSV_COLS if c in master.columns]
        master[master_cols].to_csv(OUT_DIR / "ALL_sectors_ranked.csv", index=False)
        pd.DataFrame(summary_rows).to_csv(OUT_DIR / "sector_summary.csv", index=False)

    print(f"\n  {BLD}Files saved:{RST}")
    print(f"    📄  {OUT_DIR}/ALL_sectors_ranked.csv  ({len(master) if all_rows else 0} rows)")
    print(f"    📄  {OUT_DIR}/sector_summary.csv")
    print(f"    📁  {OUT_DIR}/  ({len(ordered)} sector CSVs)")
    print()


if __name__ == "__main__":
    run_sector_report()
