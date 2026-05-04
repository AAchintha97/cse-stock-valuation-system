"""
pipeline/ranking_engine.py
==========================
Composite Scoring + BUY/WATCH/AVOID Ranking + Excel Report Writer

Final Score = 0.35 × Return  +  0.25 × FV Gap  +  0.20 × Quality
            − 0.10 × Risk    +  0.10 × Liquidity

All component scores are 0–100 percentile ranks within the full cross-section.
Stocks below the minimum daily turnover threshold have their score halved.

Signal thresholds:
  BUY   → top 25% of final scores
  WATCH → 40th–75th percentile
  AVOID → below 40th percentile

Produces:
  output/CSE_Results.xlsx  (7 sheets, colour-coded)
  output/daily_rankings.csv
  output/predictions_12m.csv
  output/fair_values.csv
  output/walkforward_cv.csv  (if walk-forward was run)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ─── Scoring helpers ───────────────────────────────────────────────────────────

def _pct(s: pd.Series, asc: bool = True) -> pd.Series:
    return s.rank(pct=True, ascending=asc, na_option="keep") * 100


def _quality(df: pd.DataFrame) -> np.ndarray:
    s, n = pd.Series(0.0, index=df.index), pd.Series(0, index=df.index)
    for col, asc in [("roe", False), ("roa", False), ("profit_margin", False), ("equity_ratio", False)]:
        if col in df.columns and df[col].notna().sum() > 3:
            s += _pct(df[col], asc).fillna(50); n += 1
    return np.where(n > 0, s / n, 50.0)


def _risk(df: pd.DataFrame) -> np.ndarray:
    s, n = pd.Series(0.0, index=df.index), pd.Series(0, index=df.index)
    for col, asc in [("debt_to_equity", False), ("high_low_spread_pct", False)]:
        if col in df.columns and df[col].notna().sum() > 3:
            s += _pct(df[col], asc).fillna(50); n += 1
    return np.where(n > 0, s / n, 50.0)


def _liquidity(df: pd.DataFrame, min_turn: float) -> pd.Series:
    if "turnover_lkr" not in df.columns:
        return pd.Series(50.0, index=df.index)
    liq = _pct(df["turnover_lkr"], asc=False).fillna(0)
    liq = liq.where(df["turnover_lkr"].fillna(0) >= min_turn, 0)
    return liq


# ─── Main ranking function ─────────────────────────────────────────────────────

def run_ranking_engine(predictions: pd.DataFrame, fair_values: pd.DataFrame,
                       features: dict, config: dict) -> pd.DataFrame:
    w = {
        "return":    config.get("rank_w_return",    0.35),
        "fv_gap":    config.get("rank_w_fv_gap",    0.25),
        "quality":   config.get("rank_w_quality",   0.20),
        "risk":      config.get("rank_w_risk",      0.10),
        "liquidity": config.get("rank_w_liquidity", 0.10),
    }
    min_turn = config.get("min_turnover", 500_000)

    # Merge fair value outputs
    fv_cols = ["symbol", "fv_blended", "fv_gap_pct", "fv_pe", "fv_pb",
               "target_pe", "target_pb", "undervalued", "confidence"]
    df = predictions.merge(
        fair_values[[c for c in fv_cols if c in fair_values.columns]],
        on="symbol", how="left"
    )

    # Merge fundamental and price features
    vm = features.get("valuation_metrics", pd.DataFrame())
    ff = features.get("fundamental_features", pd.DataFrame())

    if not vm.empty:
        vm_pull = ["symbol", "pe_ratio_clean", "pb_ratio_clean", "div_yield_pct",
                   "roe", "roa", "profit_margin", "equity_ratio", "debt_to_equity",
                   "high_low_spread_pct", "turnover_lkr", "data_quality"]
        df = df.merge(vm[[c for c in vm_pull if c in vm.columns]], on="symbol", how="left")

    # Component scores
    df["_ret"]   = _pct(df["predicted_return_pct"], asc=False).fillna(50)
    df["_fv"]    = _pct(df.get("fv_gap_pct", pd.Series(dtype=float)), asc=False).fillna(50)
    df["quality_score"]   = _quality(df).round(2)
    df["risk_score"]      = _risk(df).round(2)
    df["liquidity_score"] = _liquidity(df, min_turn).round(2)

    df["final_score"] = (
        w["return"]    * df["_ret"]
      + w["fv_gap"]    * df["_fv"]
      + w["quality"]   * df["quality_score"]
      - w["risk"]      * df["risk_score"]
      + w["liquidity"] * df["liquidity_score"]
    ).round(2)

    # Penalty for illiquid stocks (halve score)
    if "turnover_lkr" in df.columns:
        ill = df["turnover_lkr"].fillna(0) < min_turn
        df.loc[ill, "final_score"] = (df.loc[ill, "final_score"] * 0.5).round(2)

    # Rankings
    df["overall_rank"] = df["final_score"].rank(ascending=False, method="min").astype(int)
    df["sector_rank"]  = (df.groupby("sector")["final_score"]
                            .rank(ascending=False, method="min").astype(int))

    # Signals
    p75 = df["final_score"].quantile(0.75)
    p40 = df["final_score"].quantile(0.40)
    df["signal"] = np.select(
        [df["final_score"] >= p75, df["final_score"] >= p40],
        ["BUY", "WATCH"], default="AVOID"
    )

    df = df.drop(columns=["_ret", "_fv"], errors="ignore")

    out_cols = [
        "overall_rank", "sector_rank", "signal",
        "company_name", "symbol", "sector",
        "close_price", "fv_blended", "fv_gap_pct", "undervalued", "confidence",
        "predicted_return_pct", "target_price_12m",
        "quality_score", "risk_score", "liquidity_score", "final_score",
        "pe_ratio_clean", "pb_ratio_clean", "roe", "div_yield_pct",
        "debt_to_equity", "turnover_lkr", "data_quality",
    ]
    df = df[[c for c in out_cols if c in df.columns]].sort_values("overall_rank")

    b = (df["signal"] == "BUY").sum()
    w2= (df["signal"] == "WATCH").sum()
    print(f"  BUY={b}  WATCH={w2}  AVOID={len(df)-b-w2}  Total={len(df)}")
    return df


# ─── Excel report writer ───────────────────────────────────────────────────────

NAVY    = "1F3864"
BUY_F   = "C8E6C9"
WATCH_F = "FFF9C4"
AVOID_F = "FFCDD2"
ALT_F   = "EBF5FB"
_thin   = Side(style="thin", color="CCCCCC")
_BDR    = Border(left=_thin, right=_thin, top=_thin, bottom=_thin)

TAB_COLORS = {
    "Daily Rankings":    "1B5E20",
    "Fair Values":       "4A148C",
    "Predictions 12M":  "006064",
    "WalkForward CV":   "880E4F",
    "Price Features":   "E65100",
    "Valuation Metrics":"1565C0",
    "Fundamental Feats":"37474F",
}

FMT_MAP = {
    "close_price": "#,##0.00",     "fv_blended":  "#,##0.00",
    "fv_pe":       "#,##0.00",     "fv_pb":       "#,##0.00",
    "target_price_12m": "#,##0.00",
    "fv_gap_pct":          "+0.00;-0.00",
    "predicted_return_pct":"+0.00;-0.00",
    "pe_ratio_clean": "0.0",       "pb_ratio_clean": "0.00",
    "roe":             "0.00%",    "roa":           "0.00%",
    "profit_margin":   "0.00%",
    "div_yield_pct":   "0.00",
    "final_score":     "0.00",     "quality_score":  "0.00",
    "risk_score":      "0.00",     "liquidity_score":"0.00",
    "share_volume":    "#,##0",    "turnover_lkr":   "#,##0",
    "IC":              "0.000",    "MAE":            "0.0000",
    "hit_rate":        "0.00%",
}


def _style_sheet(ws, freeze_col: int = 3):
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = _BDR
    for ri in range(2, ws.max_row + 1):
        fill = ALT_F if ri % 2 == 0 else "FFFFFF"
        for cell in ws[ri]:
            cell.fill = PatternFill("solid", fgColor=fill)
            cell.font = Font(name="Arial", size=9)
            cell.alignment = Alignment(horizontal="left", vertical="center")
            cell.border = _BDR
    for col in ws.columns:
        mx = max((len(str(c.value)) if c.value else 0) for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(mx + 3, 40)
    ws.freeze_panes = ws.cell(row=2, column=freeze_col + 1)
    ws.row_dimensions[1].height = 22


def _colour_signals(ws, sig_idx: int):
    fills  = {"BUY": BUY_F,   "WATCH": WATCH_F, "AVOID": AVOID_F}
    colors = {"BUY": "1B5E20","WATCH": "F57F17", "AVOID": "B71C1C"}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        cell = row[sig_idx - 1]
        sig  = str(cell.value).upper() if cell.value else ""
        if sig in fills:
            for c in row:
                c.fill = PatternFill("solid", fgColor=fills[sig])
            cell.font = Font(name="Arial", bold=True, color=colors[sig], size=9)


def _apply_formats(ws, df: pd.DataFrame):
    for ci, col in enumerate(df.columns, start=1):
        fmt = FMT_MAP.get(col)
        if fmt:
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=ci, max_col=ci):
                for cell in row:
                    cell.number_format = fmt


def write_excel_report(data, features, fair_values, predictions, rankings,
                       wf_results, config):
    out_dir  = Path(config["output_dir"])
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "CSE_Results.xlsx"

    wf_df = (wf_results or {}).get("results_df", pd.DataFrame())

    sheets = [
        ("Daily Rankings",    rankings),
        ("Fair Values",       fair_values),
        ("Predictions 12M",   predictions.drop(columns=["model_used", "inference_mode"], errors="ignore")),
        ("WalkForward CV",    wf_df),
        ("Price Features",    features.get("price_features",       pd.DataFrame())),
        ("Valuation Metrics", features.get("valuation_metrics",    pd.DataFrame())),
        ("Fundamental Feats", features.get("fundamental_features", pd.DataFrame())),
    ]

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for name, df in sheets:
            tgt = df if (df is not None and not (hasattr(df, "empty") and df.empty)) \
                  else pd.DataFrame({"note": ["No data available"]})
            tgt.to_excel(writer, sheet_name=name, index=False)

    wb = load_workbook(out_path)
    for name, df in sheets:
        if name not in wb.sheetnames:
            continue
        ws = wb[name]
        ws.sheet_properties.tabColor = TAB_COLORS.get(name, "000000")
        _style_sheet(ws)
        if df is not None and hasattr(df, "columns") and len(df.columns) > 0:
            _apply_formats(ws, df)
        if name == "Daily Rankings" and "signal" in rankings.columns:
            _colour_signals(ws, list(rankings.columns).index("signal") + 1)

    wb.save(out_path)

    # Save CSVs
    rankings.to_csv(out_dir / "daily_rankings.csv",    index=False)
    predictions.to_csv(out_dir / "predictions_12m.csv", index=False)
    fair_values.to_csv(out_dir / "fair_values.csv",     index=False)
    if not wf_df.empty:
        wf_df.to_csv(out_dir / "walkforward_cv.csv", index=False)

    print(f"  Excel report saved → {out_path}")
