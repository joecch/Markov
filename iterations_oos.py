"""Out-of-sample strategy iteration with train/val/test split.

User constraints:
  - Max bet = $100 (no $200 cap escalation)
  - Sizing must scale DOWN based on signals; never up
  - PRIMARY KPI: Sharpe Ratio on TEST set
  - Use train/val/test splits to avoid in-sample overfitting
  - Bring in as many auxiliary data signals as possible

Splits (date-based):
  - Train:      2016-01-01 to 2021-12-31  (~6 years; Markov matrices fit here)
  - Validation: 2022-01-01 to 2023-12-31  (~2 years; OOS sanity check)
  - Test:       2024-01-01 to today        (~2.5 years; the honest score)

Aux tickers: VIX, VIX9D, SKEW, TLT, IEF, HYG, LQD, GLD, SLV, UUP, DBC, XLU
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import iterations as it
import markov as mk

# ============ Constants ============

CFG = json.loads((Path(__file__).parent / "cfg" / "config.json").read_text())
TICKERS = CFG["tickers"]
YEARS = CFG["years"]
BASE_BET = CFG["base_bet"]   # $100 — the max
TRADING_DAYS = CFG["trading_days"]

PROJECT_DIR = Path(__file__).parent
XLSX_PATH = PROJECT_DIR / "markov_results.xlsx"

AUX_TICKERS = {
    "VIX":   "^VIX",
    "VIX9D": "^VIX9D",
    "SKEW":  "^SKEW",
    "TLT":   "TLT",
    "IEF":   "IEF",
    "HYG":   "HYG",
    "LQD":   "LQD",
    "GLD":   "GLD",
    "SLV":   "SLV",
    "UUP":   "UUP",
    "DBC":   "DBC",
    "XLU":   "XLU",
}

TRAIN_END = pd.Timestamp("2022-01-01")
VAL_END = pd.Timestamp("2024-01-01")

# Reuse styling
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

# Highlight palettes
FONT_ROBUST = Font(name="Calibri", size=10, bold=True, color="217346")
FILL_ROBUST = PatternFill("solid", fgColor="C6EFCE")
FONT_TEST_WIN = Font(name="Calibri", size=10, bold=True, color="1F3864")
FILL_TEST_WIN = PatternFill("solid", fgColor="DDEBF7")


# ============ Data loading ============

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

    print("Auxiliary data:")
    aux_close = {}
    aux_rets = {}
    for label, ticker in AUX_TICKERS.items():
        try:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            close = df["Close"].squeeze()
            if len(close) < 100:
                print(f"  [warn] {label}: insufficient data; skipping")
                continue
            aux_close[label] = close
            aux_rets[label] = close.pct_change().dropna()
            print(f"  {label}: {len(close)} obs")
        except Exception as e:
            print(f"  [warn] {label}: {e}")

    return markets, aux_close, aux_rets, start, end


def make_split_mask(index):
    return {
        "train": pd.Series(index < TRAIN_END, index=index),
        "val":   pd.Series((index >= TRAIN_END) & (index < VAL_END), index=index),
        "test":  pd.Series(index >= VAL_END, index=index),
    }


# ============ Helpers ============

def _scale_vix_soft(v):
    if pd.isna(v) or v < 20:
        return 1.0
    if v < 25:
        return 0.75
    if v < 30:
        return 0.5
    return 0.25


def _matrix_2d(states):
    """2-day transition matrix from a state Series."""
    s = np.asarray(states)
    if len(s) < 3:
        return pd.DataFrame()
    pairs = [f"{a},{b}" for a, b in zip(s[:-2], s[1:-1])]
    nxt = s[2:]
    counts = pd.crosstab(pd.Series(pairs), pd.Series(nxt))
    return counts.div(counts.sum(axis=1), axis=0)


def _matrix_3d(states):
    s = np.asarray(states)
    if len(s) < 4:
        return pd.DataFrame()
    triples = [f"{a},{b},{c}" for a, b, c in zip(s[:-3], s[1:-2], s[2:-1])]
    nxt = s[3:]
    counts = pd.crosstab(pd.Series(triples), pd.Series(nxt))
    return counts.div(counts.sum(axis=1), axis=0)


# ============ Strategy framework ============

# Each strategy is a generator over the daily PnL series.
# It runs over the FULL period (so stateful strategies have continuous state),
# then we slice the resulting daily_pnl by phase mask to compute per-phase metrics.

def _bet_up(state, size):
    """Resolve a single day's bet. Returns daily_pnl."""
    if size < 1e-9:
        return 0.0
    return size if state == "Up" else -size


def strat_base_flat(rets, states, **kw):
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        daily_pnl[t] = _bet_up(states.iloc[t], BASE_BET)
    return pd.Series(daily_pnl, index=rets.index)


def strat_vix_half_25(rets, states, vix, **kw):
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        v = vix_a.iloc[t]
        size = BASE_BET * (0.5 if (pd.notna(v) and v > 25) else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_vix_half_20(rets, states, vix, **kw):
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        v = vix_a.iloc[t]
        size = BASE_BET * (0.5 if (pd.notna(v) and v > 20) else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_vix_soft(rets, states, vix, **kw):
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        size = BASE_BET * _scale_vix_soft(vix_a.iloc[t])
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_vix_zscore(rets, states, vix, window=60, **kw):
    vix_a = vix.reindex(rets.index).ffill()
    rm = vix_a.rolling(window, min_periods=20).mean()
    rs = vix_a.rolling(window, min_periods=20).std()
    z = (vix_a - rm) / rs
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        size = BASE_BET * (0.5 if (pd.notna(z.iloc[t]) and z.iloc[t] > 1.0) else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_vix_skip_30(rets, states, vix, **kw):
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        v = vix_a.iloc[t]
        if pd.notna(v) and v > 30:
            continue
        daily_pnl[t] = _bet_up(states.iloc[t], BASE_BET)
    return pd.Series(daily_pnl, index=rets.index)


def strat_vix_term(rets, states, vix, vix9d, **kw):
    vix_a = vix.reindex(rets.index).ffill()
    v9_a = vix9d.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        v, v9 = vix_a.iloc[t], v9_a.iloc[t]
        size = BASE_BET * (0.5 if (pd.notna(v) and pd.notna(v9) and v9 > v) else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_skew_aware(rets, states, skew, threshold=140, **kw):
    s_a = skew.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        s = s_a.iloc[t]
        size = BASE_BET * (0.5 if (pd.notna(s) and s > threshold) else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def _aux_filter(rets, states, aux_rets, threshold, direction="up", **kw):
    """Half bet when aux had move >threshold (direction) yesterday."""
    a = aux_rets.reindex(rets.index).ffill().fillna(0)
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        if t < 1:
            size = BASE_BET
        else:
            y = a.iloc[t-1]
            trig = (y > threshold) if direction == "up" else (y < threshold)
            size = BASE_BET * (0.5 if trig else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_tlt_filter(rets, states, tlt_rets, **kw):
    return _aux_filter(rets, states, tlt_rets, threshold=0.005, direction="up")


def strat_gld_filter(rets, states, gld_rets, **kw):
    return _aux_filter(rets, states, gld_rets, threshold=0.005, direction="up")


def strat_hyg_filter(rets, states, hyg_rets, **kw):
    return _aux_filter(rets, states, hyg_rets, threshold=-0.005, direction="down")


def strat_dxy_filter(rets, states, uup_rets, **kw):
    return _aux_filter(rets, states, uup_rets, threshold=0.003, direction="up")


def strat_xlu_outperf(rets, states, xlu_rets, **kw):
    """Half when XLU (utilities, defensive) outperformed SPX yesterday."""
    xlu_a = xlu_rets.reindex(rets.index).ffill().fillna(0)
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        if t < 1:
            size = BASE_BET
        else:
            spx_y = rets.iloc[t-1]
            xlu_y = xlu_a.iloc[t-1]
            # Defensive outperforming = risk-off
            trig = (xlu_y > spx_y) and (xlu_y > 0)
            size = BASE_BET * (0.5 if trig else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_multi_risk(rets, states, vix, tlt_rets, gld_rets, uup_rets, **kw):
    """Half when 2+ of {VIX>25, TLT up, GLD up, UUP up}."""
    vix_a = vix.reindex(rets.index).ffill()
    tlt_a = tlt_rets.reindex(rets.index).ffill().fillna(0)
    gld_a = gld_rets.reindex(rets.index).ffill().fillna(0)
    uup_a = uup_rets.reindex(rets.index).ffill().fillna(0)
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        if t < 1:
            size = BASE_BET
        else:
            n = (
                int(pd.notna(vix_a.iloc[t]) and vix_a.iloc[t] > 25)
                + int(tlt_a.iloc[t-1] > 0.005)
                + int(gld_a.iloc[t-1] > 0.005)
                + int(uup_a.iloc[t-1] > 0.003)
            )
            size = BASE_BET * (0.5 if n >= 2 else 1.0)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_multi_risk_graded(rets, states, vix, tlt_rets, gld_rets, uup_rets, **kw):
    """Continuous scaling: size = $100 * (1 - 0.2 * n_risk_signals)."""
    vix_a = vix.reindex(rets.index).ffill()
    tlt_a = tlt_rets.reindex(rets.index).ffill().fillna(0)
    gld_a = gld_rets.reindex(rets.index).ffill().fillna(0)
    uup_a = uup_rets.reindex(rets.index).ffill().fillna(0)
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        if t < 1:
            size = BASE_BET
        else:
            n = (
                int(pd.notna(vix_a.iloc[t]) and vix_a.iloc[t] > 25)
                + int(tlt_a.iloc[t-1] > 0.005)
                + int(gld_a.iloc[t-1] > 0.005)
                + int(uup_a.iloc[t-1] > 0.003)
            )
            size = BASE_BET * max(0.2, 1.0 - 0.2 * n)
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_anti_martingale(rets, states, **kw):
    """Anti-Martingale: $100 after win, halve after loss (down to $25 floor),
    reset to $100 immediately after a win."""
    daily_pnl = np.zeros(len(rets))
    size = BASE_BET
    for t in range(len(rets)):
        bet_size = size
        pnl = _bet_up(states.iloc[t], bet_size)
        daily_pnl[t] = pnl
        if pnl > 0:
            size = BASE_BET
        elif pnl < 0:
            size = max(25, size * 0.5)  # halve, floor at $25
    return pd.Series(daily_pnl, index=rets.index)


def strat_vol_target(rets, states, target_vol=0.01, window=20, **kw):
    """Vol-targeted: size = $100 * min(1, target_vol / realized_vol_20d)."""
    realized = rets.rolling(window, min_periods=5).std()
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        rv = realized.iloc[t]
        if pd.isna(rv) or rv == 0:
            scale = 1.0
        else:
            scale = min(1.0, target_vol / rv)
        size = BASE_BET * scale
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_drawdown_aware(rets, states, dd_thresh=-1000, **kw):
    """Scale down when in equity drawdown. size = $100 * max(0.3, 1 + dd/dd_thresh)
    where dd is current drawdown ($, negative). dd_thresh=-1000 means full size
    at no DD, $30 floor at $1000 DD."""
    daily_pnl = np.zeros(len(rets))
    cum = 0.0
    peak = 0.0
    for t in range(len(rets)):
        dd = cum - peak  # negative or zero
        scale = max(0.3, 1.0 + dd / dd_thresh) if dd < 0 else 1.0
        size = BASE_BET * scale
        pnl = _bet_up(states.iloc[t], size)
        daily_pnl[t] = pnl
        cum += pnl
        peak = max(peak, cum)
    return pd.Series(daily_pnl, index=rets.index)


def strat_kelly_2d_train(rets, states, m2d_train, scale=4, **kw):
    """Half-Kelly using TRAINING 2-day matrix. size = $100 * max(0, 2p-1) * scale, capped $100."""
    daily_pnl = np.zeros(len(rets))
    s = np.asarray(states)
    for t in range(2, len(rets)):
        key = f"{s[t-2]},{s[t-1]}"
        if key not in m2d_train.index:
            size = BASE_BET  # fallback
        else:
            p = m2d_train.loc[key, "Up"]
            kelly = max(0.0, 2 * p - 1)
            size = min(BASE_BET, BASE_BET * kelly * scale)
        if size < 1:
            continue
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_sel_2d_train(rets, states, m2d_train, threshold=0.55, **kw):
    """Bet $100 only when training 2-day P(Up) >= threshold."""
    daily_pnl = np.zeros(len(rets))
    s = np.asarray(states)
    for t in range(2, len(rets)):
        key = f"{s[t-2]},{s[t-1]}"
        if key not in m2d_train.index or m2d_train.loc[key, "Up"] < threshold:
            continue
        daily_pnl[t] = _bet_up(states.iloc[t], BASE_BET)
    return pd.Series(daily_pnl, index=rets.index)


def strat_sel_2d_vix_soft_train(rets, states, vix, m2d_train, threshold=0.55, **kw):
    """2-day selective (training matrix) + graduated VIX scaling."""
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    s = np.asarray(states)
    for t in range(2, len(rets)):
        key = f"{s[t-2]},{s[t-1]}"
        if key not in m2d_train.index or m2d_train.loc[key, "Up"] < threshold:
            continue
        size = BASE_BET * _scale_vix_soft(vix_a.iloc[t])
        if size < 1:
            continue
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_sel_3d_vix_soft_train(rets, states, vix, m3d_train, threshold=0.55, **kw):
    """3-day selective (training matrix) + graduated VIX scaling."""
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    s = np.asarray(states)
    for t in range(3, len(rets)):
        key = f"{s[t-3]},{s[t-2]},{s[t-1]}"
        if key not in m3d_train.index or m3d_train.loc[key, "Up"] < threshold:
            continue
        size = BASE_BET * _scale_vix_soft(vix_a.iloc[t])
        if size < 1:
            continue
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_composite_zscore(rets, states, vix, tlt_rets, gld_rets, hyg_rets, uup_rets, **kw):
    """Continuous risk score blending VIX_zscore + cross-asset cues.
    size = $100 * sigmoid(-score), so high risk -> small size."""
    vix_a = vix.reindex(rets.index).ffill()
    rm = vix_a.rolling(60, min_periods=20).mean()
    rs = vix_a.rolling(60, min_periods=20).std()
    vix_z = (vix_a - rm) / rs
    tlt_a = tlt_rets.reindex(rets.index).ffill().fillna(0)
    gld_a = gld_rets.reindex(rets.index).ffill().fillna(0)
    hyg_a = hyg_rets.reindex(rets.index).ffill().fillna(0)
    uup_a = uup_rets.reindex(rets.index).ffill().fillna(0)

    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        if t < 1:
            score = 0
        else:
            score = 0.0
            if pd.notna(vix_z.iloc[t]):
                score += np.clip(vix_z.iloc[t], -2, 2) * 0.5
            score += np.clip(tlt_a.iloc[t-1] * 100, -2, 2) * 0.3
            score += np.clip(gld_a.iloc[t-1] * 100, -2, 2) * 0.3
            score += np.clip(-hyg_a.iloc[t-1] * 100, -2, 2) * 0.3
            score += np.clip(uup_a.iloc[t-1] * 100, -2, 2) * 0.3
        # Lower score -> larger size; high score -> small size
        scale = 1.0 / (1.0 + np.exp(score))  # sigmoid(-score)
        size = BASE_BET * scale
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


# Markov-sequence sizing (bets UP every day; sizes UP on high-P(Up) sequences)
BOOST_SEQS_3D = {("Down", "Up", "Down"), ("Down", "Down", "Down")}  # D-U-D, D-D-D


def _is_boost_day(states, t):
    return t >= 3 and (states.iloc[t-3], states.iloc[t-2], states.iloc[t-1]) in BOOST_SEQS_3D


def strat_size_up(rets, states, **kw):
    """Bet UP every day. $200 when prior-3 sequence is D-U-D or D-D-D
    (historical P(Up) ~ 59%), else $100. No VIX gate."""
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        size = 2 * BASE_BET if _is_boost_day(states, t) else BASE_BET
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


def strat_combined(rets, states, vix, window=60, **kw):
    """Bet UP every day. VIX has PRIORITY: if VIX 60-day z-score > +1 -> halve
    to $50. Otherwise $200 on a D-U-D / D-D-D boost day, else $100.
    (Only size up when VIX is below the halve criterion.)"""
    vix_a = vix.reindex(rets.index).ffill()
    rm = vix_a.rolling(window, min_periods=20).mean()
    rs = vix_a.rolling(window, min_periods=20).std()
    z = (vix_a - rm) / rs
    daily_pnl = np.zeros(len(rets))
    for t in range(len(rets)):
        zt = z.iloc[t]
        if pd.notna(zt) and zt > 1.0:
            size = 0.5 * BASE_BET            # VIX halve (priority)
        elif _is_boost_day(states, t):
            size = 2 * BASE_BET              # size up only when VIX calm
        else:
            size = BASE_BET
        daily_pnl[t] = _bet_up(states.iloc[t], size)
    return pd.Series(daily_pnl, index=rets.index)


# ============ Strategy registry ============

STRATEGIES = [
    # name, description, fn, args, aux_dependencies
    ("BASE_FLAT",       "Flat $100 every day, no resizing (the new baseline)",
        strat_base_flat,        {}, []),

    # VIX-based variance reduction
    ("VIX_HALF_25",     "Halve bet when VIX > 25",
        strat_vix_half_25,      {}, ["vix"]),
    ("VIX_HALF_20",     "Halve bet when VIX > 20",
        strat_vix_half_20,      {}, ["vix"]),
    ("VIX_SOFT",        "Graduated VIX: 1.0/0.75/0.5/0.25 at <20/20-25/25-30/>30",
        strat_vix_soft,         {}, ["vix"]),
    ("VIX_ZSCORE",      "Halve when 60d VIX z-score > +1 (regime-shift detector)",
        strat_vix_zscore,       {"window": 60}, ["vix"]),
    ("VIX_SKIP_30",     "Skip entirely when VIX > 30",
        strat_vix_skip_30,      {}, ["vix"]),
    ("VIX_TERM",        "Halve when VIX9D > VIX (backwardation)",
        strat_vix_term,         {}, ["vix", "vix9d"]),

    # Other vol/tail signals
    ("SKEW_AWARE",      "Halve when SKEW > 140",
        strat_skew_aware,       {"threshold": 140}, ["skew"]),

    # Cross-asset filters
    ("TLT_FILTER",      "Halve when TLT (long bonds) up >0.5% yesterday",
        strat_tlt_filter,       {}, ["tlt_rets"]),
    ("GLD_FILTER",      "Halve when GLD up >0.5% yesterday",
        strat_gld_filter,       {}, ["gld_rets"]),
    ("HYG_FILTER",      "Halve when HYG (high yield) down >0.5% yesterday",
        strat_hyg_filter,       {}, ["hyg_rets"]),
    ("DXY_FILTER",      "Halve when UUP (dollar) up >0.3% yesterday",
        strat_dxy_filter,       {}, ["uup_rets"]),
    ("XLU_OUTPERF",     "Halve when XLU (utilities) outperformed SPX yesterday",
        strat_xlu_outperf,      {}, ["xlu_rets"]),

    # Multi-signal combinations
    ("MULTI_RISK",      "Halve if 2+ of {VIX>25, TLT up, GLD up, UUP up}",
        strat_multi_risk,       {}, ["vix", "tlt_rets", "gld_rets", "uup_rets"]),
    ("MULTI_GRADED",    "Continuous: size = $100 * max(0.2, 1 - 0.2*n_risk_signals)",
        strat_multi_risk_graded, {}, ["vix", "tlt_rets", "gld_rets", "uup_rets"]),
    ("COMPOSITE_Z",     "Continuous sigmoid risk score from VIXz + TLT + GLD + HYG + UUP",
        strat_composite_zscore, {}, ["vix", "tlt_rets", "gld_rets", "hyg_rets", "uup_rets"]),

    # Sizing-only innovations (no aux data)
    ("ANTI_MART",       "Anti-Martingale: $100 -> half after each loss (floor $25), reset on win",
        strat_anti_martingale,  {}, []),
    ("VOL_TARGET",      "Vol-targeted: size = $100 * min(1, 1% / 20d realized vol)",
        strat_vol_target,       {"target_vol": 0.01, "window": 20}, []),
    ("DD_AWARE",        "Drawdown-aware: scale down in drawdown, floor at 30% size",
        strat_drawdown_aware,   {"dd_thresh": -1000}, []),

    # Markov-based (matrix from TRAINING only)
    ("KELLY_2D_TR",     "Half-Kelly using TRAINING 2-day matrix: $100*max(0,2p-1)*4, capped",
        strat_kelly_2d_train,   {"scale": 4}, ["m2d_train"]),
    ("SEL_2D_TR",       "Bet $100 only when TRAINING 2-day P(Up|state) >= 55%",
        strat_sel_2d_train,     {"threshold": 0.55}, ["m2d_train"]),
    ("SEL_2D_VIX_TR",   "Training 2-day selective + graduated VIX scaling",
        strat_sel_2d_vix_soft_train, {"threshold": 0.55}, ["vix", "m2d_train"]),
    ("SEL_3D_VIX_TR",   "Training 3-day selective + graduated VIX scaling",
        strat_sel_3d_vix_soft_train, {"threshold": 0.55}, ["vix", "m3d_train"]),

    # Markov-sequence sizing (bet UP every day; size UP on high-P(Up) sequences)
    ("SIZE_UP",         "Bet UP; $200 on prior-3 = D-U-D or D-D-D (P(Up)~59%), else $100",
        strat_size_up,          {}, []),
    ("COMBINED",        "VIX priority: $50 if VIX z>1; else $200 on D-U-D/D-D-D; else $100 (all UP)",
        strat_combined,         {}, ["vix"]),
]


# ============ Metrics per phase ============

def compute_phase_metrics(daily_pnl: pd.Series, phase_mask: pd.Series) -> dict:
    """Compute metrics over a phase window from a full-period daily_pnl Series."""
    pnl = daily_pnl[phase_mask]
    if len(pnl) == 0:
        return None
    cum = pnl.cumsum()
    cum_pnl = float(cum.iloc[-1])
    mean_d = pnl.mean()
    std_d = pnl.std()
    sharpe = float(mean_d / std_d * np.sqrt(TRADING_DAYS)) if std_d > 0 else 0.0
    trades = pnl[pnl != 0]
    n_trades = len(trades)
    n_wins = int((trades > 0).sum())
    n_losses = int((trades < 0).sum())
    win_rate = n_wins / n_trades * 100 if n_trades else 0.0
    avg_per_trade = trades.sum() / n_trades if n_trades else 0.0
    peak = cum.cummax()
    dd = cum - peak
    max_dd = float(dd.min())
    return {
        "n_trades": n_trades,
        "n_wins": n_wins,
        "n_losses": n_losses,
        "win_rate": win_rate,
        "avg_per_trade": avg_per_trade,
        "cum_pnl": cum_pnl,
        "sharpe": sharpe,
        "max_dd": max_dd,
    }


# ============ Run ============

def run_all(markets, aux_close, aux_rets):
    """For each market, run all strategies on full period, compute per-phase metrics."""
    all_results = {}
    for name, data in markets.items():
        rets, states = data["rets"], data["states"]
        masks = make_split_mask(rets.index)
        # Compute matrices from TRAINING phase only
        train_states = states[masks["train"]]
        m2d_train = _matrix_2d(train_states)
        m3d_train = _matrix_3d(train_states)

        market_results = {}
        for sname, sdesc, fn, args, deps in STRATEGIES:
            # Build kwargs from dependencies
            kwargs = dict(args)
            ok = True
            for dep in deps:
                if dep == "m2d_train":
                    kwargs["m2d_train"] = m2d_train
                elif dep == "m3d_train":
                    kwargs["m3d_train"] = m3d_train
                elif dep == "vix":
                    if "VIX" in aux_close:
                        kwargs["vix"] = aux_close["VIX"]
                    else:
                        ok = False; break
                elif dep == "vix9d":
                    if "VIX9D" in aux_close:
                        kwargs["vix9d"] = aux_close["VIX9D"]
                    else:
                        ok = False; break
                elif dep == "skew":
                    if "SKEW" in aux_close:
                        kwargs["skew"] = aux_close["SKEW"]
                    else:
                        ok = False; break
                elif dep.endswith("_rets"):
                    key = dep.replace("_rets", "").upper()
                    if key in aux_rets:
                        kwargs[dep] = aux_rets[key]
                    else:
                        ok = False; break
            if not ok:
                market_results[sname] = {"phases": {"train": None, "val": None, "test": None}, "desc": sdesc, "full": None}
                continue

            try:
                daily_pnl = fn(rets, states, **kwargs)
            except Exception as e:
                print(f"  [error] {name} / {sname}: {e}")
                market_results[sname] = {"phases": {"train": None, "val": None, "test": None}, "desc": sdesc, "full": None}
                continue

            phases = {p: compute_phase_metrics(daily_pnl, masks[p]) for p in ["train", "val", "test"]}
            full = compute_phase_metrics(daily_pnl, pd.Series(True, index=rets.index))
            market_results[sname] = {"phases": phases, "desc": sdesc, "full": full}
        all_results[name] = market_results
    return all_results


def classify(all_results, baseline_name="BASE_FLAT"):
    """Tag strategies: TEST_WIN (test Sharpe > baseline), ROBUST (also val Sharpe > baseline)."""
    tags = {}
    for market, strats in all_results.items():
        base = strats[baseline_name]["phases"]
        base_test_sh = base["test"]["sharpe"] if base["test"] else 0
        base_val_sh = base["val"]["sharpe"] if base["val"] else 0
        market_tags = {}
        for name, info in strats.items():
            ph = info["phases"]
            if ph["test"] is None:
                market_tags[name] = {"test_win": False, "robust": False, "na": True}
                continue
            test_sh = ph["test"]["sharpe"]
            val_sh = ph["val"]["sharpe"] if ph["val"] else 0
            test_win = test_sh > base_test_sh and name != baseline_name
            robust = test_win and val_sh > base_val_sh
            market_tags[name] = {"test_win": test_win, "robust": robust, "na": False}
        tags[market] = market_tags
    return tags


# ============ Sheet writer ============

def _set_widths(ws, widths):
    for i, w in enumerate(widths):
        ws.column_dimensions[get_column_letter(i + 1)].width = w


def _title_row(ws, row, c0, end_col, value, font, fill=None, height=22):
    cell = ws.cell(row=row, column=c0, value=value)
    cell.font = font
    cell.alignment = ALIGN_CENTER
    if fill:
        cell.fill = fill
    ws.merge_cells(start_row=row, start_column=c0, end_row=row, end_column=end_col)
    ws.row_dimensions[row].height = height


def _write_strategy_defs(ws, start_row, end_col):
    row = start_row
    _title_row(ws, row, 1, end_col, "Strategy Definitions", FONT_TABLE_TITLE, FILL_LIGHT_BLUE, 18)
    row += 1
    for c, h in [(1, "Strategy"), (2, "Description")]:
        cell = ws.cell(row=row, column=c, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_LEFT
        cell.border = BORDER_CELL
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
    row += 1
    for i, (name, desc, *_) in enumerate(STRATEGIES):
        band = FILL_BAND if i % 2 == 1 else None
        is_base = name == "BASE_FLAT"
        lf = Font(name="Calibri", size=10, bold=True, color=mk.NAVY) if is_base else FONT_LABEL
        cells = [(1, name, lf), (2, desc, FONT_DATA)]
        for col, val, fnt in cells:
            cell = ws.cell(row=row, column=col, value=val)
            cell.font = fnt
            cell.alignment = ALIGN_LEFT
            cell.border = BORDER_CELL
            if band:
                cell.fill = band
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
        row += 1
    return row + 1


def _write_summary_table(ws, start_row, end_col, all_results, tags):
    """Best test-Sharpe per market, + robust count."""
    row = start_row
    _title_row(ws, row, 1, end_col,
               "TEST-set Sharpe Leaderboard  —  best strategy per market (and is it robust on validation?)",
               FONT_TABLE_TITLE, FILL_LIGHT_BLUE, 20)
    row += 1
    headers = ["Market", "Best Strategy", "Test Sharpe", "Δ vs Base", "Val Sharpe", "Robust?", "Test Cum P&L"]
    for j, h in enumerate(headers):
        cell = ws.cell(row=row, column=j + 1, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
        cell.border = BORDER_CELL
    row += 1

    for i, (market, strats) in enumerate(all_results.items()):
        base = strats["BASE_FLAT"]["phases"]
        base_test_sh = base["test"]["sharpe"] if base["test"] else 0
        base_val_sh = base["val"]["sharpe"] if base["val"] else 0

        # Best by test Sharpe
        best_name, best_phases = None, None
        for n, info in strats.items():
            ph = info["phases"]
            if ph["test"] is None:
                continue
            if best_phases is None or ph["test"]["sharpe"] > best_phases["test"]["sharpe"]:
                best_name, best_phases = n, ph

        d_test = best_phases["test"]["sharpe"] - base_test_sh
        d_val = best_phases["val"]["sharpe"] - base_val_sh if best_phases["val"] else 0
        is_robust = d_test > 0 and d_val > 0
        fill = FILL_ROBUST if is_robust else (FILL_TEST_WIN if d_test > 0 else None)
        lf = FONT_ROBUST if is_robust else (FONT_TEST_WIN if d_test > 0 else FONT_LABEL)
        df = FONT_ROBUST if is_robust else (FONT_TEST_WIN if d_test > 0 else FONT_DATA)
        cells = [
            (1, market, None, ALIGN_LEFT, lf),
            (2, best_name, None, ALIGN_LEFT, df),
            (3, best_phases["test"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df),
            (4, f"{d_test:+.2f}", None, ALIGN_RIGHT, df),
            (5, best_phases["val"]["sharpe"] if best_phases["val"] else 0, FMT_RATIO, ALIGN_RIGHT, df),
            (6, "Yes" if is_robust else "No", None, ALIGN_CENTER, df),
            (7, best_phases["test"]["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df),
        ]
        for col, val, fmt, align, font in cells:
            cell = ws.cell(row=row, column=col, value=val)
            cell.font = font
            cell.alignment = align
            cell.border = BORDER_CELL
            if fmt:
                cell.number_format = fmt
            if fill:
                cell.fill = fill
        row += 1
    return row + 1


BENCH_START = 10  # benchmark block starts at column J (gap at column 9)
BENCH_HEADERS = ["10Y Sharpe", "10Y Win Rate", "10Y Cum P&L", "10Y Max DD"]
BENCH_END = BENCH_START + len(BENCH_HEADERS) - 1  # column 13


def _write_market_detail(ws, start_row, market_name, ticker, strats, tags, end_col):
    row = start_row
    _title_row(ws, row, 1, end_col, f"{market_name}   ({ticker})",
               FONT_MARKET_HEADER, FILL_NAVY, 22)
    # Benchmark block header band (same row, to the right of the gap column)
    _title_row(ws, row, BENCH_START, BENCH_END,
               "Full 10-Year Benchmark", FONT_MARKET_HEADER, FILL_NAVY, 22)
    row += 1

    headers = ["Strategy", "Train Sharpe", "Val Sharpe", "Test Sharpe",
               "Test WR", "Test Cum", "Test DD", "Note"]
    for j, h in enumerate(headers):
        cell = ws.cell(row=row, column=j + 1, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
        cell.border = BORDER_CELL
    for j, h in enumerate(BENCH_HEADERS):
        cell = ws.cell(row=row, column=BENCH_START + j, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER
        cell.border = BORDER_CELL
    row += 1

    # Sort: BASE first, then by Test Sharpe desc (N/A at bottom)
    def sort_key(item):
        name, info = item
        if name == "BASE_FLAT":
            return (-1, 0)
        ph = info["phases"]
        if ph["test"] is None:
            return (2, 0)
        return (0, -ph["test"]["sharpe"])

    sorted_strats = sorted(strats.items(), key=sort_key)

    base = strats["BASE_FLAT"]["phases"]
    base_test_sh = base["test"]["sharpe"] if base["test"] else 0

    for i, (name, info) in enumerate(sorted_strats):
        ph = info["phases"]
        t = tags[name]
        is_baseline = name == "BASE_FLAT"
        if ph["test"] is None:
            cell = ws.cell(row=row, column=1, value=name)
            cell.font = FONT_LABEL; cell.alignment = ALIGN_LEFT; cell.border = BORDER_CELL
            cell2 = ws.cell(row=row, column=2, value="(N/A — missing aux data)")
            cell2.font = FONT_DATA; cell2.alignment = ALIGN_LEFT; cell2.border = BORDER_CELL
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
            row += 1
            continue

        if t["robust"]:
            fill, lf, df = FILL_ROBUST, FONT_ROBUST, FONT_ROBUST
            note = "ROBUST"
        elif t["test_win"]:
            fill, lf, df = FILL_TEST_WIN, FONT_TEST_WIN, FONT_TEST_WIN
            note = "Test-win"
        elif is_baseline:
            fill = None
            lf = Font(name="Calibri", size=10, bold=True, color=mk.NAVY)
            df = Font(name="Calibri", size=10, bold=True, color=mk.NAVY)
            note = "[baseline]"
        else:
            band = FILL_BAND if i % 2 == 1 else None
            fill, lf, df = band, FONT_LABEL, FONT_DATA
            note = ""

        cells = [
            (1, name, None, ALIGN_LEFT, lf),
            (2, ph["train"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df),
            (3, ph["val"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df),
            (4, ph["test"]["sharpe"], FMT_RATIO, ALIGN_RIGHT, df),
            (5, ph["test"]["win_rate"] / 100, FMT_PCT, ALIGN_RIGHT, df),
            (6, ph["test"]["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (7, ph["test"]["max_dd"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (8, note, None, ALIGN_CENTER, df),
        ]
        for col, val, fmt, align, font in cells:
            cell = ws.cell(row=row, column=col, value=val)
            cell.font = font
            cell.alignment = align
            cell.border = BORDER_CELL
            if fmt:
                cell.number_format = fmt
            if fill:
                cell.fill = fill

        # Full 10-year benchmark block (same row fill for visual continuity)
        full = info.get("full")
        if full is not None:
            bench = [
                (full["sharpe"], FMT_RATIO),
                (full["win_rate"] / 100, FMT_PCT),
                (full["cum_pnl"], FMT_DOLLAR),
                (full["max_dd"], FMT_DOLLAR),
            ]
            for j, (bval, bfmt) in enumerate(bench):
                cell = ws.cell(row=row, column=BENCH_START + j, value=bval)
                cell.font = df
                cell.alignment = ALIGN_RIGHT
                cell.border = BORDER_CELL
                cell.number_format = bfmt
                if fill:
                    cell.fill = fill
        row += 1
    return row + 1


def append_oos_sheet(xlsx_path, markets, all_results, tags, start, end):
    wb = load_workbook(xlsx_path)
    # Remove old names (rename Iterations OOS -> BackTest)
    for old in ("Iterations OOS", "BackTest"):
        if old in wb.sheetnames:
            del wb[old]
    ws = wb.create_sheet("BackTest")
    ws.sheet_view.showGridLines = False

    end_col = 8
    full_col = BENCH_END  # 13 — titles span the full width incl. benchmark block
    # cols 1-8 detail, 9 gap, 10-13 benchmark
    _set_widths(ws, [18, 14, 14, 14, 12, 16, 16, 14, 3, 13, 14, 16, 16])

    _title_row(ws, 1, 1, full_col,
               "BACKTEST   —   Strategy Comparison  (bet UP daily; sizing varies $50-$200)",
               FONT_TITLE, height=28)
    _title_row(ws, 2, 1, full_col,
               f"Train: {start.date()} -> {(TRAIN_END - pd.Timedelta(days=1)).date()}    |    "
               f"Validation: {TRAIN_END.date()} -> {(VAL_END - pd.Timedelta(days=1)).date()}    |    "
               f"Test: {VAL_END.date()} -> {end.date()}    |    Benchmark: full 10 years",
               FONT_SUBTITLE, height=18)
    gen = pd.Timestamp.today().strftime("%Y-%m-%d")
    _title_row(ws, 3, 1, full_col,
               f"Generated: {gen}    |    1:1 binary payout. Markov matrices fit on TRAINING data only. "
               f"Green = robust (beats baseline test AND val Sharpe). Blue = test-only win.",
               FONT_META, height=14)

    row = 5
    row = _write_summary_table(ws, row, end_col, all_results, tags)
    row = _write_strategy_defs(ws, row, end_col)

    for market_name, market_strats in all_results.items():
        ticker = next((t for n, t in TICKERS.items() if n == market_name), "^?")
        row = _write_market_detail(ws, row, market_name, ticker,
                                    market_strats, tags[market_name], end_col)

    # Footer
    train_end_str = (TRAIN_END - pd.Timedelta(days=1)).date()
    val_end_str = (VAL_END - pd.Timedelta(days=1)).date()
    footer_row = ws.max_row + 2
    cell = ws.cell(
        row=footer_row, column=1,
        value=(f"Notes: Train ({start.date()} to {train_end_str}) is for fitting Markov transition "
               f"matrices and rolling statistics. Validation ({TRAIN_END.date()} to {val_end_str}) "
               f"is OOS — never used for fitting. Test ({VAL_END.date()} onward) is the honest score. "
               f"ROBUST = beats baseline Sharpe on BOTH validation AND test. Source: Yahoo Finance via yfinance."),
    )
    cell.font = FONT_FOOTER
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.merge_cells(start_row=footer_row, start_column=1, end_row=footer_row, end_column=BENCH_END)
    ws.row_dimensions[footer_row].height = 55

    ws.freeze_panes = "A5"
    wb.save(xlsx_path)


# ============ Main ============

def _seq_rows(states):
    """All 1-to-5-day Up/Down sequences -> (seq_str, n, p_up%, freq%), sorted by P(Up)."""
    from collections import defaultdict
    sym = np.where(states.values == "Up", "U", "D")
    n = len(sym)
    rows = []
    for k in range(1, 6):
        cnt = defaultdict(lambda: [0, 0])
        for t in range(k, n):
            cnt[tuple(sym[t - k:t])][0 if sym[t] == "U" else 1] += 1
        for key, (u, d) in cnt.items():
            tot = u + d
            rows.append((" ".join(key), tot, u / tot * 100, tot / n * 100))
    rows.sort(key=lambda r: -r[2])
    return rows


def append_sequence_sheet(xlsx_path, markets, thr=58.0, min_n=30):
    """Write/refresh 'Sequence Probabilities' sheet from the latest data."""
    wb = load_workbook(xlsx_path)
    sn = "Sequence Probabilities"
    if sn in wb.sheetnames:
        del wb[sn]
    ws = wb.create_sheet(sn)
    ws.sheet_view.showGridLines = False

    block_w, gap = 5, 1
    nm = len(markets)
    last_col = 1 + (nm - 1) * (block_w + gap) + (block_w - 1)
    for i in range(nm):
        c0 = 1 + i * (block_w + gap)
        for j, wd in enumerate([14, 6, 9, 14, 8]):
            ws.column_dimensions[get_column_letter(c0 + j)].width = wd
        if i < nm - 1:
            ws.column_dimensions[get_column_letter(c0 + block_w)].width = 3

    _title_row(ws, 1, 1, last_col,
               "EVENT-SEQUENCE PROBABILITIES  —  P(next day = Up | prior 1-5 day Up/Down sequence)",
               FONT_TITLE, height=28)
    gen = pd.Timestamp.today().strftime("%Y-%m-%d")
    _title_row(ws, 2, 1, last_col,
               f"Generated: {gen}  |  Sequence oldest->yesterday (U=Up, D=Down).  "
               f"Green = P(Up) > {thr:.0f}% with n >= {min_n}.  Refreshed from latest data each backtest run.",
               FONT_SUBTITLE, height=16)

    for i, (name, data) in enumerate(markets.items()):
        c0 = 1 + i * (block_w + gap)
        end_c = c0 + block_w - 1
        states = data["states"]
        base = (states.values == "Up").mean() * 100
        _title_row(ws, 4, c0, end_c, f"{name}   ({data['ticker']})",
                   FONT_MARKET_HEADER, FILL_NAVY, 22)
        bc = ws.cell(row=5, column=c0, value=f"Base P(Up) = {base:.2f}%")
        bc.font = FONT_META
        ws.merge_cells(start_row=5, start_column=c0, end_row=5, end_column=end_c)

        for j, h in enumerate(["Sequence", "n", "P(Up)", "95% band", "Freq"]):
            cell = ws.cell(row=6, column=c0 + j, value=h)
            cell.font = FONT_COL_HEADER
            cell.fill = FILL_LIGHTER_BLUE
            cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
            cell.border = BORDER_CELL

        rows = _seq_rows(states)
        r = 7
        for k, (seq, n, p, freq) in enumerate(rows):
            hot = p > thr and n >= min_n
            band = FILL_BAND if (k % 2 == 1 and not hot) else None
            fill = FILL_ROBUST if hot else band
            lf = FONT_ROBUST if hot else FONT_LABEL
            df = FONT_ROBUST if hot else FONT_DATA
            half = 1.96 * (p / 100 * (1 - p / 100) / n) ** 0.5 * 100
            cells = [
                (c0, seq, None, ALIGN_LEFT, lf),
                (c0 + 1, n, FMT_INT, ALIGN_RIGHT, df),
                (c0 + 2, p / 100, FMT_PCT, ALIGN_RIGHT, df),
                (c0 + 3, f"{p-half:.1f}-{p+half:.1f}%", None, ALIGN_RIGHT, df),
                (c0 + 4, freq / 100, FMT_PCT, ALIGN_RIGHT, df),
            ]
            for col, val, fmt, align, font in cells:
                cell = ws.cell(row=r, column=col, value=val)
                cell.font = font
                cell.alignment = align
                cell.border = BORDER_CELL
                if fmt:
                    cell.number_format = fmt
                if fill:
                    cell.fill = fill
            r += 1

    ws.freeze_panes = "A7"
    wb.save(xlsx_path)


def main():
    print("Loading data...")
    markets, aux_close, aux_rets, start, end = get_all_data()
    print()

    print("Running strategies (full period, split into phases for metrics)...")
    all_results = run_all(markets, aux_close, aux_rets)
    tags = classify(all_results)
    print()

    # Print leaderboards
    for market, strats in all_results.items():
        base_test = strats["BASE_FLAT"]["phases"]["test"]
        base_val = strats["BASE_FLAT"]["phases"]["val"]
        print(f"=== {market} (test baseline Sharpe={base_test['sharpe']:.2f}, "
              f"val baseline Sharpe={base_val['sharpe']:.2f}) ===")
        sorted_strats = sorted(
            [(n, info) for n, info in strats.items() if info["phases"]["test"] is not None],
            key=lambda x: -x[1]["phases"]["test"]["sharpe"],
        )
        for n, info in sorted_strats[:10]:
            ph = info["phases"]
            t = tags[market][n]
            tag = ""
            if t["robust"]: tag = "★ROBUST"
            elif t["test_win"]: tag = "↑test"
            elif n == "BASE_FLAT": tag = "[base]"
            print(f"  {n:<16} "
                  f"train Sh={ph['train']['sharpe']:>5.2f}  "
                  f"val Sh={ph['val']['sharpe']:>5.2f}  "
                  f"TEST Sh={ph['test']['sharpe']:>5.2f}  "
                  f"WR={ph['test']['win_rate']:>5.2f}%  "
                  f"Cum=${ph['test']['cum_pnl']:>+9,.0f}  "
                  f"DD=${ph['test']['max_dd']:>+8,.0f}  {tag}")
        nas = [n for n, info in strats.items() if info["phases"]["test"] is None]
        if nas:
            print(f"  N/A: {nas}")
        print()

    print(f"Writing to {XLSX_PATH}...")
    append_oos_sheet(XLSX_PATH, markets, all_results, tags, start, end)
    append_sequence_sheet(XLSX_PATH, markets)
    print("Done.")


if __name__ == "__main__":
    main()
