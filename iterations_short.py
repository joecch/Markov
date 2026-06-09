"""Long/Short strategy iteration — bet UP or DOWN, 1:1 payout, max bet $100.

Context: user now allows betting DOWN as well as UP (binary, 1:1 payout).
Primary goal: Sharpe Ratio. Special focus: fix the 2022 bear year.

Baseline (must keep for comparison):
  BASE_FLAT_LONG = bet UP $100 every day (long-only, no resizing).

Constraints:
  - Max bet $100, sizing can scale DOWN only (no escalation).
  - Direction (up/down) chosen by the strategy from lagged signals (no look-ahead).

Split: 60 / 20 / 20 train / validation / test, by observation count, 10y window.
Markov matrices fit on TRAIN only. Trend/momentum rules are inherently OOS.

Output: appends "Iterations L-S" sheet. Does NOT touch existing sheets.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import iterations as it
import iterations_oos as oos
import markov as mk

CFG = json.loads((Path(__file__).parent / "cfg" / "config.json").read_text())
TICKERS = CFG["tickers"]
YEARS = CFG["years"]
BASE_BET = CFG["base_bet"]   # $100 max
TRADING_DAYS = CFG["trading_days"]

PROJECT_DIR = Path(__file__).parent
XLSX_PATH = PROJECT_DIR / "markov_results.xlsx"

AUX_TICKERS = {"VIX": "^VIX", "TLT": "TLT", "GLD": "GLD", "HYG": "HYG", "UUP": "UUP"}

# Styling
FONT_TITLE = it.FONT_TITLE
FONT_SUBTITLE = it.FONT_SUBTITLE
FONT_META = it.FONT_META
FONT_MARKET_HEADER = it.FONT_MARKET_HEADER
FONT_TABLE_TITLE = it.FONT_TABLE_TITLE
FONT_COL_HEADER = it.FONT_COL_HEADER
FONT_LABEL = it.FONT_LABEL
FONT_DATA = it.FONT_DATA
FONT_FOOTER = it.FONT_FOOTER
FILL_NAVY = it.FILL_NAVY
FILL_LIGHT_BLUE = it.FILL_LIGHT_BLUE
FILL_LIGHTER_BLUE = it.FILL_LIGHTER_BLUE
FILL_BAND = it.FILL_BAND
BORDER_CELL = it.BORDER_CELL
ALIGN_CENTER = it.ALIGN_CENTER
ALIGN_LEFT = it.ALIGN_LEFT
ALIGN_RIGHT = it.ALIGN_RIGHT
FMT_DOLLAR = it.FMT_DOLLAR
FMT_PCT = it.FMT_PCT
FMT_INT = it.FMT_INT
FMT_RATIO = it.FMT_RATIO

FONT_ROBUST = Font(name="Calibri", size=10, bold=True, color="217346")
FILL_ROBUST = PatternFill("solid", fgColor="C6EFCE")
FONT_TEST_WIN = Font(name="Calibri", size=10, bold=True, color="1F3864")
FILL_TEST_WIN = PatternFill("solid", fgColor="DDEBF7")
RED = "C00000"


# ============ Data ============

def get_all_data():
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    print(f"Window: {start.date()} -> {end.date()}")
    markets = {}
    for name, ticker in TICKERS.items():
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        close = df["Close"].squeeze()
        rets = close.pct_change().dropna()
        states = pd.Series(np.where(rets >= 0, "Up", "Down"), index=rets.index)
        markets[name] = {"ticker": ticker, "close": close, "rets": rets, "states": states}
        print(f"  {name}: {len(states)} obs")
    print("Auxiliary:")
    aux_close, aux_rets = {}, {}
    for label, ticker in AUX_TICKERS.items():
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        c = df["Close"].squeeze()
        aux_close[label] = c
        aux_rets[label] = c.pct_change().dropna()
        print(f"  {label}: {len(c)} obs")
    return markets, aux_close, aux_rets, start, end


def make_split_60_20_20(index):
    n = len(index)
    i1 = int(n * 0.6)
    i2 = int(n * 0.8)
    pos = np.arange(n)
    return {
        "train": pd.Series(pos < i1, index=index),
        "val":   pd.Series((pos >= i1) & (pos < i2), index=index),
        "test":  pd.Series(pos >= i2, index=index),
    }, index[i1], index[i2]


# ============ Signal builders (all lagged — no look-ahead) ============

def _trend_dir(close, idx, window, ema=False):
    ma = close.ewm(span=window, adjust=False).mean() if ema else close.rolling(window).mean()
    sig = np.where(close > ma, 1.0, -1.0)
    sig = pd.Series(sig, index=close.index).shift(1).reindex(idx)
    return sig.values


def _trend_dir_band(close, idx, window, band=0.03):
    """Hysteresis: go long when close>MA, short only when close<MA*(1-band); else hold."""
    ma = close.rolling(window).mean()
    c = close.reindex(close.index)
    dirs = np.full(len(close), np.nan)
    cur = 1.0
    cvals = c.values
    mvals = ma.values
    for i in range(len(close)):
        if np.isnan(mvals[i]):
            dirs[i] = 1.0
            continue
        if cvals[i] > mvals[i]:
            cur = 1.0
        elif cvals[i] < mvals[i] * (1 - band):
            cur = -1.0
        dirs[i] = cur
    return pd.Series(dirs, index=close.index).shift(1).reindex(idx).values


def _dual_ma_dir(close, idx, fast, slow):
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = np.where(f > s, 1.0, -1.0)
    return pd.Series(sig, index=close.index).shift(1).reindex(idx).values


def _mom_dir(rets, window):
    m = rets.rolling(window).sum()
    sig = np.sign(m).replace(0, 1.0)
    return sig.shift(1).values


def _markov_dir(states, matrix, order):
    s = np.asarray(states)
    dirs = np.ones(len(states))
    for t in range(order, len(states)):
        if order == 2:
            key = f"{s[t-2]},{s[t-1]}"
        else:
            key = f"{s[t-3]},{s[t-2]},{s[t-1]}"
        if key in matrix.index:
            p = matrix.loc[key, "Up"]
            dirs[t] = 1.0 if p >= 0.5 else -1.0
    return dirs


def _markov_conf(states, matrix, order, scale=4):
    """Direction + confidence size = min(1, |2p-1|*scale)."""
    s = np.asarray(states)
    dirs = np.ones(len(states))
    sizes = np.ones(len(states))
    for t in range(order, len(states)):
        key = f"{s[t-2]},{s[t-1]}" if order == 2 else f"{s[t-3]},{s[t-2]},{s[t-1]}"
        if key in matrix.index:
            p = matrix.loc[key, "Up"]
            dirs[t] = 1.0 if p >= 0.5 else -1.0
            sizes[t] = min(1.0, abs(2 * p - 1) * scale)
    return dirs, sizes


# ============ Scale builders (sizing in [0,1]) ============

def _scale_ones(idx):
    return np.ones(len(idx))


def _scale_vix_z(vix, idx, window=60):
    v = vix.reindex(idx).ffill()
    rm = v.rolling(window, min_periods=20).mean()
    rs = v.rolling(window, min_periods=20).std()
    z = (v - rm) / rs
    return np.where(z.gt(1.0).fillna(False).values, 0.5, 1.0)


def _scale_vix_soft(vix, idx):
    v = vix.reindex(idx).ffill()
    return v.apply(oos._scale_vix_soft).values


def _scale_composite(aux_close, aux_rets, idx):
    vix = aux_close["VIX"]
    v = vix.reindex(idx).ffill()
    rm = v.rolling(60, min_periods=20).mean()
    rs = v.rolling(60, min_periods=20).std()
    vix_z = (v - rm) / rs
    tlt = aux_rets["TLT"].reindex(idx).ffill().fillna(0)
    gld = aux_rets["GLD"].reindex(idx).ffill().fillna(0)
    hyg = aux_rets["HYG"].reindex(idx).ffill().fillna(0)
    uup = aux_rets["UUP"].reindex(idx).ffill().fillna(0)
    scales = np.ones(len(idx))
    for i in range(len(idx)):
        if i < 1:
            scales[i] = 1.0
            continue
        score = 0.0
        if pd.notna(vix_z.iloc[i]):
            score += np.clip(vix_z.iloc[i], -2, 2) * 0.5
        score += np.clip(tlt.iloc[i-1] * 100, -2, 2) * 0.3
        score += np.clip(gld.iloc[i-1] * 100, -2, 2) * 0.3
        score += np.clip(-hyg.iloc[i-1] * 100, -2, 2) * 0.3
        score += np.clip(uup.iloc[i-1] * 100, -2, 2) * 0.3
        scales[i] = 1.0 / (1.0 + np.exp(score))
    return scales


# ============ Core runner ============

def _run(rets, states, dir_arr, scale_arr):
    st = np.asarray(states)
    daily = np.zeros(len(rets))
    for t in range(len(rets)):
        d = dir_arr[t]
        if np.isnan(d):
            d = 1.0
        if d == 0:
            continue
        sc = scale_arr[t]
        if np.isnan(sc):
            sc = 1.0
        size = BASE_BET * sc
        if size < 1e-9:
            continue
        pred_up = d > 0
        actual_up = st[t] == "Up"
        daily[t] = size if pred_up == actual_up else -size
    return pd.Series(daily, index=rets.index)


# ============ Strategy definitions (ctx -> daily_pnl Series) ============

def make_strategies():
    """Return list of (name, desc, fn) where fn(ctx)->Series."""
    S = []

    def add(name, desc, fn):
        S.append((name, desc, fn))

    # Baseline — LONG ONLY every day
    add("BASE_FLAT_LONG", "Baseline: bet UP $100 every day (long only, no resizing)",
        lambda c: _run(c["rets"], c["states"], np.ones(len(c["rets"])), _scale_ones(c["idx"])))

    # Pure directional trend-following
    add("TREND_50", "Direction = UP if close>SMA50 else DOWN (long+short)",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 50), _scale_ones(c["idx"])))
    add("TREND_100", "Direction = UP if close>SMA100 else DOWN",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 100), _scale_ones(c["idx"])))
    add("TREND_200", "Direction = UP if close>SMA200 else DOWN",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 200), _scale_ones(c["idx"])))
    add("TREND_200_EMA", "Direction = UP if close>EMA200 else DOWN",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 200, ema=True), _scale_ones(c["idx"])))
    add("TREND_200_BAND", "Trend-200 with 3% hysteresis band (short only when close<SMA200*0.97)",
        lambda c: _run(c["rets"], c["states"], _trend_dir_band(c["close"], c["idx"], 200, 0.03), _scale_ones(c["idx"])))
    add("DUAL_50_200", "Direction = UP if SMA50>SMA200 else DOWN (golden/death cross)",
        lambda c: _run(c["rets"], c["states"], _dual_ma_dir(c["close"], c["idx"], 50, 200), _scale_ones(c["idx"])))

    # Momentum directional
    add("MOM_20", "Direction = sign of trailing 20-day return",
        lambda c: _run(c["rets"], c["states"], _mom_dir(c["rets"], 20), _scale_ones(c["idx"])))
    add("MOM_60", "Direction = sign of trailing 60-day return",
        lambda c: _run(c["rets"], c["states"], _mom_dir(c["rets"], 60), _scale_ones(c["idx"])))

    # Markov directional (training matrix)
    add("MARKOV_2D_DIR", "Direction from TRAIN 2-day matrix: UP if P(Up|state)>=0.5 else DOWN",
        lambda c: _run(c["rets"], c["states"], _markov_dir(c["states"], c["m2d"], 2), _scale_ones(c["idx"])))
    add("MARKOV_3D_DIR", "Direction from TRAIN 3-day matrix: UP if P(Up|state)>=0.5 else DOWN",
        lambda c: _run(c["rets"], c["states"], _markov_dir(c["states"], c["m3d"], 3), _scale_ones(c["idx"])))

    def _markov_conf_run(c):
        d, s = _markov_conf(c["states"], c["m2d"], 2, scale=4)
        return _run(c["rets"], c["states"], d, s)
    add("MARKOV_2D_CONF", "TRAIN 2-day direction, size = min(1,|2p-1|*4) (confidence sizing)",
        _markov_conf_run)

    # Directional trend + VIX sizing
    add("TREND_200_VIXZ", "Trend-200 direction + halve when VIX z-score>1",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 200), _scale_vix_z(c["aux"]["VIX"], c["idx"])))
    add("TREND_200_SOFT", "Trend-200 direction + graduated VIX scaling",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 200), _scale_vix_soft(c["aux"]["VIX"], c["idx"])))
    add("TREND_200_COMPOSITE", "Trend-200 direction + composite risk-score sizing",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 200), _scale_composite(c["aux"], c["aux_rets"], c["idx"])))
    add("TREND_200_BAND_VIXZ", "Trend-200 banded direction + VIX z scaling",
        lambda c: _run(c["rets"], c["states"], _trend_dir_band(c["close"], c["idx"], 200, 0.03), _scale_vix_z(c["aux"]["VIX"], c["idx"])))
    add("MARKOV_2D_DIR_VIXZ", "TRAIN 2-day direction + halve when VIX z-score>1",
        lambda c: _run(c["rets"], c["states"], _markov_dir(c["states"], c["m2d"], 2), _scale_vix_z(c["aux"]["VIX"], c["idx"])))
    add("MOM_60_VIXZ", "Momentum-60 direction + VIX z scaling",
        lambda c: _run(c["rets"], c["states"], _mom_dir(c["rets"], 60), _scale_vix_z(c["aux"]["VIX"], c["idx"])))

    # Agreement strategies — only bet when trend & markov agree, else flat
    def _agree(c, scale_arr):
        td = _trend_dir(c["close"], c["idx"], 200)
        md = _markov_dir(c["states"], c["m2d"], 2)
        d = np.where((~np.isnan(td)) & (np.sign(td) == np.sign(md)), md, 0.0)
        return _run(c["rets"], c["states"], d, scale_arr)
    add("TREND_MARKOV_AGREE", "Bet only when Trend-200 and Markov-2D agree on direction, else flat",
        lambda c: _agree(c, _scale_ones(c["idx"])))
    add("TREND_MARKOV_AGREE_VIXZ", "Trend+Markov agreement direction + VIX z scaling",
        lambda c: _agree(c, _scale_vix_z(c["aux"]["VIX"], c["idx"])))

    # Long-biased with conditional short + VIX (combines the prior winner with regime short)
    add("LONG_VIXZ_SHORT_BEAR",
        "Long+VIXz normally; flip to DOWN only when close<SMA200 (regime short) + VIX z scaling",
        lambda c: _run(c["rets"], c["states"], _trend_dir(c["close"], c["idx"], 200), _scale_vix_z(c["aux"]["VIX"], c["idx"])))

    return S


# ============ Metrics ============

def phase_metrics(daily_pnl, mask):
    return oos.compute_phase_metrics(daily_pnl, mask)


def year_metrics(daily_pnl, year):
    mask = pd.Series(daily_pnl.index.year == year, index=daily_pnl.index)
    return oos.compute_phase_metrics(daily_pnl, mask)


# ============ Run ============

def run_all(markets, aux_close, aux_rets):
    results = {}
    for name, data in markets.items():
        rets, states, close = data["rets"], data["states"], data["close"]
        masks, b_train, b_val = make_split_60_20_20(rets.index)
        train_states = states[masks["train"]]
        m2d = oos._matrix_2d(train_states)
        m3d = oos._matrix_3d(train_states)
        ctx = {
            "rets": rets, "states": states, "close": close, "idx": rets.index,
            "aux": aux_close, "aux_rets": aux_rets, "m2d": m2d, "m3d": m3d,
        }
        market_results = {}
        for sname, sdesc, fn in make_strategies():
            try:
                daily = fn(ctx)
            except Exception as e:
                print(f"  [error] {name}/{sname}: {e}")
                market_results[sname] = {"desc": sdesc, "phases": None}
                continue
            market_results[sname] = {
                "desc": sdesc,
                "phases": {p: phase_metrics(daily, masks[p]) for p in ["train", "val", "test"]},
                "y2022": year_metrics(daily, 2022),
                "full": oos.compute_phase_metrics(daily, pd.Series(True, index=rets.index)),
            }
        results[name] = (market_results, b_train, b_val)
    return results


def classify(results, baseline="BASE_FLAT_LONG"):
    tags = {}
    for market, (strats, _, _) in results.items():
        base = strats[baseline]["phases"]
        base_test = base["test"]["sharpe"]
        base_val = base["val"]["sharpe"]
        mt = {}
        for name, info in strats.items():
            if info["phases"] is None:
                mt[name] = {"test_win": False, "robust": False}
                continue
            tsh = info["phases"]["test"]["sharpe"]
            vsh = info["phases"]["val"]["sharpe"]
            test_win = tsh > base_test and name != baseline
            robust = test_win and vsh > base_val
            mt[name] = {"test_win": test_win, "robust": robust}
        tags[market] = mt
    return tags


# ============ Sheet writer ============

def _w(ws, widths):
    for i, wd in enumerate(widths):
        ws.column_dimensions[get_column_letter(i + 1)].width = wd


def _title(ws, row, c0, ec, val, font, fill=None, h=22):
    cell = ws.cell(row=row, column=c0, value=val)
    cell.font = font
    cell.alignment = ALIGN_CENTER
    if fill:
        cell.fill = fill
    ws.merge_cells(start_row=row, start_column=c0, end_row=row, end_column=ec)
    ws.row_dimensions[row].height = h


def _hdr(ws, row, headers):
    for j, h in enumerate(headers):
        cell = ws.cell(row=row, column=j + 1, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
        cell.border = BORDER_CELL


def _cell(ws, row, col, val, fmt, align, font, fill=None):
    cell = ws.cell(row=row, column=col, value=val)
    cell.font = font
    cell.alignment = align
    cell.border = BORDER_CELL
    if fmt:
        cell.number_format = fmt
    if fill:
        cell.fill = fill


def append_sheet(xlsx_path, results, tags, start, end, b_train_dates):
    wb = load_workbook(xlsx_path)
    sn = "Iterations L-S"
    if sn in wb.sheetnames:
        del wb[sn]
    ws = wb.create_sheet(sn)
    ws.sheet_view.showGridLines = False
    end_col = 10
    _w(ws, [24, 11, 11, 11, 13, 12, 14, 14, 12, 10])

    _title(ws, 1, 1, end_col,
           "LONG / SHORT ITERATIONS   —   Sharpe Optimization  (bet UP or DOWN, max $100, 1:1 payout)",
           FONT_TITLE, h=28)
    one_market = next(iter(results.values()))
    bt, bv = one_market[1], one_market[2]
    _title(ws, 2, 1, end_col,
           f"Split 60/20/20 by count  |  Train: {start.date()} to {bt.date()}  |  "
           f"Val: {bt.date()} to {bv.date()}  |  Test: {bv.date()} to {end.date()}",
           FONT_SUBTITLE, h=18)
    gen = pd.Timestamp.today().strftime("%Y-%m-%d")
    _title(ws, 3, 1, end_col,
           f"Generated: {gen}  |  Baseline = LONG ONLY every day. Markov matrices fit on TRAIN only. "
           f"Green = robust (beats baseline Sharpe on val AND test). Blue = test-only win.",
           FONT_META, h=14)

    row = 5

    # ---- 2022 Bear-Year Spotlight ----
    _title(ws, row, 1, end_col,
           "2022 Bear-Year Spotlight  —  can long/short turn the bear year positive?",
           FONT_TABLE_TITLE, FILL_LIGHT_BLUE, 20)
    row += 1
    _hdr(ws, row, ["Market", "Baseline 2022 P&L", "Baseline 2022 Sharpe",
                   "Best-2022 Strategy", "Best 2022 P&L", "Best 2022 Sharpe",
                   "Δ P&L", "Δ Sharpe", "", ""])
    row += 1
    for i, (market, (strats, _, _)) in enumerate(results.items()):
        band = FILL_BAND if i % 2 == 1 else None
        base_y = strats["BASE_FLAT_LONG"]["y2022"]
        valid = [(n, info) for n, info in strats.items()
                 if info["phases"] is not None and info["y2022"] is not None]
        best_n, best_info = max(valid, key=lambda x: x[1]["y2022"]["sharpe"])
        by = best_info["y2022"]
        dpnl = by["cum_pnl"] - base_y["cum_pnl"]
        dsh = by["sharpe"] - base_y["sharpe"]
        improve = dsh > 0
        fill = FILL_ROBUST if improve else band
        lf = FONT_ROBUST if improve else FONT_LABEL
        df = FONT_ROBUST if improve else FONT_DATA
        base_pnl_font = Font(name="Calibri", size=10, color=RED) if base_y["cum_pnl"] < 0 else df
        _cell(ws, row, 1, market, None, ALIGN_LEFT, lf, fill)
        _cell(ws, row, 2, base_y["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, base_pnl_font, fill)
        _cell(ws, row, 3, base_y["sharpe"], FMT_RATIO, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 4, best_n, None, ALIGN_LEFT, df, fill)
        _cell(ws, row, 5, by["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 6, by["sharpe"], FMT_RATIO, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 7, f"{dpnl:+,.0f}", None, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 8, f"{dsh:+.2f}", None, ALIGN_RIGHT, df, fill)
        for col in (9, 10):
            _cell(ws, row, col, None, None, ALIGN_RIGHT, df, fill)
        row += 1
    row += 1

    # ---- TEST Sharpe leaderboard ----
    _title(ws, row, 1, end_col,
           "TEST-set Sharpe Leaderboard  —  best strategy per market (robust on validation?)",
           FONT_TABLE_TITLE, FILL_LIGHT_BLUE, 20)
    row += 1
    _hdr(ws, row, ["Market", "Best Strategy", "Test Sharpe", "Δ vs Base",
                   "Val Sharpe", "Robust?", "Test Cum P&L", "Test Max DD", "", ""])
    row += 1
    for i, (market, (strats, _, _)) in enumerate(results.items()):
        band = FILL_BAND if i % 2 == 1 else None
        base = strats["BASE_FLAT_LONG"]["phases"]
        valid = [(n, info) for n, info in strats.items() if info["phases"] is not None]
        best_n, best_info = max(valid, key=lambda x: x[1]["phases"]["test"]["sharpe"])
        bp = best_info["phases"]
        d_test = bp["test"]["sharpe"] - base["test"]["sharpe"]
        d_val = bp["val"]["sharpe"] - base["val"]["sharpe"]
        robust = d_test > 0 and d_val > 0
        fill = FILL_ROBUST if robust else (FILL_TEST_WIN if d_test > 0 else band)
        lf = FONT_ROBUST if robust else (FONT_TEST_WIN if d_test > 0 else FONT_LABEL)
        df = FONT_ROBUST if robust else (FONT_TEST_WIN if d_test > 0 else FONT_DATA)
        _cell(ws, row, 1, market, None, ALIGN_LEFT, lf, fill)
        _cell(ws, row, 2, best_n, None, ALIGN_LEFT, df, fill)
        _cell(ws, row, 3, bp["test"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 4, f"{d_test:+.2f}", None, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 5, bp["val"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 6, "Yes" if robust else "No", None, ALIGN_CENTER, df, fill)
        _cell(ws, row, 7, bp["test"]["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df, fill)
        _cell(ws, row, 8, bp["test"]["max_dd"], FMT_DOLLAR, ALIGN_RIGHT, df, fill)
        for col in (9, 10):
            _cell(ws, row, col, None, None, ALIGN_RIGHT, df, fill)
        row += 1
    row += 1

    # ---- Strategy definitions ----
    _title(ws, row, 1, end_col, "Strategy Definitions", FONT_TABLE_TITLE, FILL_LIGHT_BLUE, 18)
    row += 1
    _cell(ws, row, 1, "Strategy", None, ALIGN_LEFT, FONT_COL_HEADER, FILL_LIGHTER_BLUE)
    _cell(ws, row, 2, "Description", None, ALIGN_LEFT, FONT_COL_HEADER, FILL_LIGHTER_BLUE)
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
    row += 1
    strat_list = make_strategies()
    market0 = next(iter(results.values()))[0]
    for i, (name, desc, _) in enumerate(strat_list):
        band = FILL_BAND if i % 2 == 1 else None
        is_base = name == "BASE_FLAT_LONG"
        lf = Font(name="Calibri", size=10, bold=True, color=mk.NAVY) if is_base else FONT_LABEL
        _cell(ws, row, 1, name, None, ALIGN_LEFT, lf, band)
        _cell(ws, row, 2, desc, None, ALIGN_LEFT, FONT_DATA, band)
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
        row += 1
    row += 1

    # ---- Per-market detail ----
    for market, (strats, _, _) in results.items():
        ticker = next((t for n, t in TICKERS.items() if n == market), "^?")
        _title(ws, row, 1, end_col, f"{market}   ({ticker})", FONT_MARKET_HEADER, FILL_NAVY, 22)
        row += 1
        _hdr(ws, row, ["Strategy", "Train Sh", "Val Sh", "Test Sh", "2022 P&L",
                       "2022 Sh", "Test Cum", "Test DD", "Test WR", "Note"])
        row += 1
        base = strats["BASE_FLAT_LONG"]["phases"]

        def skey(item):
            n, info = item
            if n == "BASE_FLAT_LONG":
                return (-1, 0)
            if info["phases"] is None:
                return (2, 0)
            return (0, -info["phases"]["test"]["sharpe"])

        for i, (name, info) in enumerate(sorted(strats.items(), key=skey)):
            t = tags[market][name]
            is_base = name == "BASE_FLAT_LONG"
            if info["phases"] is None:
                _cell(ws, row, 1, name, None, ALIGN_LEFT, FONT_LABEL)
                _cell(ws, row, 2, "(N/A)", None, ALIGN_LEFT, FONT_DATA)
                row += 1
                continue
            ph = info["phases"]
            y22 = info["y2022"]
            if t["robust"]:
                fill, lf, df, note = FILL_ROBUST, FONT_ROBUST, FONT_ROBUST, "ROBUST"
            elif t["test_win"]:
                fill, lf, df, note = FILL_TEST_WIN, FONT_TEST_WIN, FONT_TEST_WIN, "Test-win"
            elif is_base:
                fill = None
                lf = Font(name="Calibri", size=10, bold=True, color=mk.NAVY)
                df = lf
                note = "[baseline]"
            else:
                band = FILL_BAND if i % 2 == 1 else None
                fill, lf, df, note = band, FONT_LABEL, FONT_DATA, ""
            y22_pnl = y22["cum_pnl"] if y22 else 0
            y22_sh = y22["sharpe"] if y22 else 0
            y22_font = Font(name="Calibri", size=10, color=RED) if (y22_pnl < 0 and not (t["robust"] or t["test_win"])) else df
            _cell(ws, row, 1, name, None, ALIGN_LEFT, lf, fill)
            _cell(ws, row, 2, ph["train"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df, fill)
            _cell(ws, row, 3, ph["val"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df, fill)
            _cell(ws, row, 4, ph["test"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df, fill)
            _cell(ws, row, 5, y22_pnl, FMT_DOLLAR, ALIGN_RIGHT, y22_font, fill)
            _cell(ws, row, 6, y22_sh, FMT_RATIO, ALIGN_RIGHT, df, fill)
            _cell(ws, row, 7, ph["test"]["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df, fill)
            _cell(ws, row, 8, ph["test"]["max_dd"], FMT_DOLLAR, ALIGN_RIGHT, df, fill)
            _cell(ws, row, 9, ph["test"]["win_rate"] / 100, FMT_PCT, ALIGN_RIGHT, df, fill)
            _cell(ws, row, 10, note, None, ALIGN_CENTER, df, fill)
            row += 1
        row += 1

    # Footer
    fr = row + 1
    cell = ws.cell(row=fr, column=1, value=(
        "Notes: Long/short with 1:1 binary payout, max bet $100, sizing scales down only. "
        "Direction signals (trend, momentum, Markov) are lagged 1 day — no look-ahead. "
        "2022 columns are calendar-year P&L/Sharpe to spotlight the bear year. "
        "ROBUST = beats LONG-ONLY baseline Sharpe on BOTH validation and test. Source: Yahoo Finance."))
    cell.font = FONT_FOOTER
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.merge_cells(start_row=fr, start_column=1, end_row=fr, end_column=end_col)
    ws.row_dimensions[fr].height = 45
    ws.freeze_panes = "A5"
    wb.save(xlsx_path)


# ============ Main ============

def main():
    print("Loading data...")
    markets, aux_close, aux_rets, start, end = get_all_data()
    print()
    print("Running long/short strategies...")
    results = run_all(markets, aux_close, aux_rets)
    tags = classify(results)
    print()

    for market, (strats, bt, bv) in results.items():
        base = strats["BASE_FLAT_LONG"]
        bph = base["phases"]
        by = base["y2022"]
        print(f"=== {market} ===")
        print(f"  Baseline LONG-ONLY:  test Sh={bph['test']['sharpe']:.2f}  "
              f"val Sh={bph['val']['sharpe']:.2f}  "
              f"2022 P&L=${by['cum_pnl']:+,.0f} (Sh={by['sharpe']:.2f})")
        ranked = sorted(
            [(n, i) for n, i in strats.items() if i["phases"] is not None],
            key=lambda x: -x[1]["phases"]["test"]["sharpe"])
        for n, info in ranked[:8]:
            ph = info["phases"]
            y = info["y2022"]
            tg = tags[market][n]
            tag = "ROBUST" if tg["robust"] else ("test+" if tg["test_win"] else ("[base]" if n == "BASE_FLAT_LONG" else ""))
            print(f"  {n:<24} train={ph['train']['sharpe']:>5.2f} val={ph['val']['sharpe']:>5.2f} "
                  f"TEST={ph['test']['sharpe']:>5.2f}  2022=${y['cum_pnl']:>+7,.0f}(Sh{y['sharpe']:>5.2f})  {tag}")
        # Best 2022
        valid = [(n, i) for n, i in strats.items() if i["y2022"] is not None]
        best22 = max(valid, key=lambda x: x[1]["y2022"]["sharpe"])
        print(f"  >> Best 2022 by Sharpe: {best22[0]}  "
              f"P&L=${best22[1]['y2022']['cum_pnl']:+,.0f}  Sh={best22[1]['y2022']['sharpe']:.2f}")
        print()

    print(f"Writing to {XLSX_PATH}...")
    one = next(iter(results.values()))
    append_sheet(XLSX_PATH, results, tags, start, end, (one[1], one[2]))
    print("Done.")


if __name__ == "__main__":
    main()
