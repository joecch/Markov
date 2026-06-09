"""Sharpe-focused strategy iteration — base $100 / cap $200 fixed.

Constraints (per user request):
  - Base bet ALWAYS $100
  - Cap is $200 (post-loss escalation, reset on win)
  - PRIMARY KPI: Sharpe Ratio
  - Bring in as many auxiliary data sources as practical

Auxiliary tickers:
  ^VIX, ^VIX9D, ^SKEW, TLT, GLD, HYG, UUP, ^TNX

Output:
  Appends a new "Iterations Sharpe" sheet to markov_results.xlsx.
  Does NOT touch any existing sheet (including the prior "Iterations" sheet).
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
BASE_BET = CFG["base_bet"]   # $100
CAP_BET = CFG["cap_bet"]     # $200
TRADING_DAYS = CFG["trading_days"]

PROJECT_DIR = Path(__file__).parent
XLSX_PATH = PROJECT_DIR / "markov_results.xlsx"

AUX_TICKERS = {
    "VIX": "^VIX",
    "VIX9D": "^VIX9D",
    "SKEW": "^SKEW",
    "TLT": "TLT",
    "GLD": "GLD",
    "HYG": "HYG",
    "UUP": "UUP",
    "TNX": "^TNX",
}

# Reuse styling from iterations.py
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
FONT_WIN_LABEL = it.FONT_WIN_LABEL
FONT_WIN_DATA = it.FONT_WIN_DATA
FILL_WIN = it.FILL_WIN

# Sharpe-positive highlight (subtle blue)
FONT_SH_LABEL = Font(name="Calibri", size=10, bold=True, color="1F3864")
FONT_SH_DATA = Font(name="Calibri", size=10, bold=True, color="1F3864")
FILL_SH = PatternFill("solid", fgColor="DDEBF7")


# ============ Strategy helpers ============

def _scale_vix_soft(v):
    """Graduated VIX scaling: 1.0 / 0.75 / 0.5 / 0.25 by tercile."""
    if pd.isna(v) or v < 20:
        return 1.0
    if v < 25:
        return 0.75
    if v < 30:
        return 0.5
    return 0.25


def _run_with_scale(rets, states, scale_fn, start_t=0, gate_fn=None):
    """Generic backtest: bet UP every day (or per gate), with cap escalation,
    scaling current_bet by scale_fn(t). gate_fn(t) returns True if we trade.
    """
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(start_t, len(rets)):
        if gate_fn is not None and not gate_fn(t):
            continue
        size = current_bet * scale_fn(t)
        if size < 1:  # effectively skip
            continue
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            current_bet = CAP_BET
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


# ============ Strategy implementations ============

def strat_baseline(rets, states, **kw):
    """$100 base, $200 cap, post-loss escalation, every day."""
    return _run_with_scale(rets, states, scale_fn=lambda t: 1.0)


def strat_vix_half_25(rets, states, vix, **kw):
    """Halve bet when VIX > 25."""
    vix_a = vix.reindex(rets.index).ffill()
    return _run_with_scale(
        rets, states,
        scale_fn=lambda t: 0.5 if (pd.notna(vix_a.iloc[t]) and vix_a.iloc[t] > 25) else 1.0,
    )


def strat_vix_half_20(rets, states, vix, **kw):
    """Halve bet when VIX > 20 (tighter)."""
    vix_a = vix.reindex(rets.index).ffill()
    return _run_with_scale(
        rets, states,
        scale_fn=lambda t: 0.5 if (pd.notna(vix_a.iloc[t]) and vix_a.iloc[t] > 20) else 1.0,
    )


def strat_vix_soft(rets, states, vix, **kw):
    """Graduated VIX scaling: 1x/<20, 0.75/20-25, 0.5/25-30, 0.25/>30."""
    vix_a = vix.reindex(rets.index).ffill()
    return _run_with_scale(rets, states, scale_fn=lambda t: _scale_vix_soft(vix_a.iloc[t]))


def strat_vix_skip_30(rets, states, vix, **kw):
    """Skip bets entirely when VIX > 30."""
    vix_a = vix.reindex(rets.index).ffill()
    return _run_with_scale(
        rets, states,
        scale_fn=lambda t: 1.0,
        gate_fn=lambda t: not (pd.notna(vix_a.iloc[t]) and vix_a.iloc[t] > 30),
    )


def strat_vix_zscore(rets, states, vix, window=60, **kw):
    """Halve when VIX z-score over rolling 60d > +1 (vol regime shift)."""
    vix_a = vix.reindex(rets.index).ffill()
    rolling_m = vix_a.rolling(window, min_periods=20).mean()
    rolling_s = vix_a.rolling(window, min_periods=20).std()
    z = (vix_a - rolling_m) / rolling_s
    return _run_with_scale(
        rets, states,
        scale_fn=lambda t: 0.5 if (pd.notna(z.iloc[t]) and z.iloc[t] > 1.0) else 1.0,
    )


def strat_vix_term(rets, states, vix, vix9d, **kw):
    """Halve when VIX9D > VIX (backwardation = near-term panic)."""
    vix_a = vix.reindex(rets.index).ffill()
    v9_a = vix9d.reindex(rets.index).ffill()
    def scale(t):
        v, v9 = vix_a.iloc[t], v9_a.iloc[t]
        return 0.5 if (pd.notna(v) and pd.notna(v9) and v9 > v) else 1.0
    return _run_with_scale(rets, states, scale_fn=scale)


def strat_skew(rets, states, skew, threshold=140, **kw):
    """Halve when SKEW > threshold (elevated tail risk)."""
    skew_a = skew.reindex(rets.index).ffill()
    def scale(t):
        s = skew_a.iloc[t]
        return 0.5 if (pd.notna(s) and s > threshold) else 1.0
    return _run_with_scale(rets, states, scale_fn=scale)


def strat_tlt_filter(rets, states, tlt_rets, threshold=0.005, **kw):
    """Halve when TLT was up > 0.5% yesterday (flight-to-safety)."""
    tlt_a = tlt_rets.reindex(rets.index).ffill().fillna(0)
    def scale(t):
        if t < 1:
            return 1.0
        return 0.5 if tlt_a.iloc[t - 1] > threshold else 1.0
    return _run_with_scale(rets, states, scale_fn=scale)


def strat_gld_filter(rets, states, gld_rets, threshold=0.005, **kw):
    """Halve when GLD was up > 0.5% yesterday (safe-haven bid)."""
    gld_a = gld_rets.reindex(rets.index).ffill().fillna(0)
    def scale(t):
        if t < 1:
            return 1.0
        return 0.5 if gld_a.iloc[t - 1] > threshold else 1.0
    return _run_with_scale(rets, states, scale_fn=scale)


def strat_dxy_filter(rets, states, uup_rets, threshold=0.003, **kw):
    """Halve when UUP (dollar) was up > 0.3% yesterday (risk-off via dollar bid)."""
    uup_a = uup_rets.reindex(rets.index).ffill().fillna(0)
    def scale(t):
        if t < 1:
            return 1.0
        return 0.5 if uup_a.iloc[t - 1] > threshold else 1.0
    return _run_with_scale(rets, states, scale_fn=scale)


def strat_hyg_filter(rets, states, hyg_rets, threshold=-0.005, **kw):
    """Halve when HYG (high yield) was DOWN >0.5% yesterday (credit stress)."""
    hyg_a = hyg_rets.reindex(rets.index).ffill().fillna(0)
    def scale(t):
        if t < 1:
            return 1.0
        return 0.5 if hyg_a.iloc[t - 1] < threshold else 1.0
    return _run_with_scale(rets, states, scale_fn=scale)


def strat_multi_risk(rets, states, vix, tlt_rets, gld_rets, uup_rets, **kw):
    """Halve when 2+ risk-off signals trigger: VIX>25 / TLT up / GLD up / UUP up."""
    vix_a = vix.reindex(rets.index).ffill()
    tlt_a = tlt_rets.reindex(rets.index).ffill().fillna(0)
    gld_a = gld_rets.reindex(rets.index).ffill().fillna(0)
    uup_a = uup_rets.reindex(rets.index).ffill().fillna(0)
    def scale(t):
        if t < 1:
            return 1.0
        n = (
            int(pd.notna(vix_a.iloc[t]) and vix_a.iloc[t] > 25)
            + int(tlt_a.iloc[t - 1] > 0.005)
            + int(gld_a.iloc[t - 1] > 0.005)
            + int(uup_a.iloc[t - 1] > 0.003)
        )
        return 0.5 if n >= 2 else 1.0
    return _run_with_scale(rets, states, scale_fn=scale)


def strat_cap_low_vix(rets, states, vix, vix_thresh=25, **kw):
    """Don't escalate cap when VIX is high (avoid doubling-up in panic)."""
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(len(rets)):
        v = vix_a.iloc[t]
        if states[t] == "Up":
            daily_pnl[t] = current_bet
            trades.append(current_bet)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -current_bet
            trades.append(-current_bet)
            if pd.notna(v) and v < vix_thresh:
                current_bet = CAP_BET
            # else stay at base — don't double up in panic regime
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_cap_mag_only(rets, states, mag_thresh=-0.005, **kw):
    """Cap only escalates after a 'meaningful' Down day (return <= -0.5%)."""
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(len(rets)):
        if states[t] == "Up":
            daily_pnl[t] = current_bet
            trades.append(current_bet)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -current_bet
            trades.append(-current_bet)
            if rets.iloc[t] < mag_thresh:
                current_bet = CAP_BET
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_sel_3d_vix_soft(rets, states, vix, threshold=0.55, **kw):
    """3-day selective entry + graduated VIX scaling."""
    m3d = it.third_order(states)
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(3, len(rets)):
        key = f"{states[t-3]},{states[t-2]},{states[t-1]}"
        if key not in m3d.index or m3d.loc[key, "Up"] < threshold:
            continue
        size = current_bet * _scale_vix_soft(vix_a.iloc[t])
        if size < 1:
            continue
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            current_bet = CAP_BET
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_sel_2d_vix_soft(rets, states, vix, threshold=0.55, **kw):
    """2-day selective entry + graduated VIX scaling."""
    m2d = mk.second_order(states)
    vix_a = vix.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(2, len(rets)):
        key = f"{states[t-2]},{states[t-1]}"
        if key not in m2d.index or m2d.loc[key, "Up"] < threshold:
            continue
        size = current_bet * _scale_vix_soft(vix_a.iloc[t])
        if size < 1:
            continue
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            current_bet = CAP_BET
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_smart_multi(
    rets, states, vix, tlt_rets, gld_rets, uup_rets, threshold=0.55, **kw
):
    """3-day selective + multi-risk halving + low-VIX-only cap escalation."""
    m3d = it.third_order(states)
    vix_a = vix.reindex(rets.index).ffill()
    tlt_a = tlt_rets.reindex(rets.index).ffill().fillna(0)
    gld_a = gld_rets.reindex(rets.index).ffill().fillna(0)
    uup_a = uup_rets.reindex(rets.index).ffill().fillna(0)
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(3, len(rets)):
        key = f"{states[t-3]},{states[t-2]},{states[t-1]}"
        if key not in m3d.index or m3d.loc[key, "Up"] < threshold:
            continue
        v = vix_a.iloc[t]
        n_risk = (
            int(pd.notna(v) and v > 25)
            + int(tlt_a.iloc[t - 1] > 0.005)
            + int(gld_a.iloc[t - 1] > 0.005)
            + int(uup_a.iloc[t - 1] > 0.003)
        )
        scale = 0.5 if n_risk >= 2 else 1.0
        size = current_bet * scale
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            # Only escalate when VIX is calm
            current_bet = CAP_BET if (pd.notna(v) and v < 25) else BASE_BET
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_sel_3d_pure(rets, states, threshold=0.56, **kw):
    """3-day selective entry + post-loss cap (no VIX). For comparison vs combos."""
    m3d = it.third_order(states)
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(3, len(rets)):
        key = f"{states[t-3]},{states[t-2]},{states[t-1]}"
        if key not in m3d.index or m3d.loc[key, "Up"] < threshold:
            continue
        if states[t] == "Up":
            daily_pnl[t] = current_bet
            trades.append(current_bet)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -current_bet
            trades.append(-current_bet)
            current_bet = CAP_BET
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


# ============ Strategy registry ============

STRATEGY_REGISTRY = [
    {"name": "BASELINE",       "desc": "$100 base / $200 cap, every day, post-loss escalation",
     "fn": strat_baseline,     "args": {}, "aux": []},

    # --- Variance reduction via VIX ---
    {"name": "VIX_HALF_25",    "desc": "Halve bet when VIX > 25 (binary threshold)",
     "fn": strat_vix_half_25,  "args": {}, "aux": ["VIX"]},
    {"name": "VIX_HALF_20",    "desc": "Halve bet when VIX > 20 (tighter binary)",
     "fn": strat_vix_half_20,  "args": {}, "aux": ["VIX"]},
    {"name": "VIX_SOFT",       "desc": "Graduated VIX scaling: 1x/<20, 0.75x/20-25, 0.5x/25-30, 0.25x/>30",
     "fn": strat_vix_soft,     "args": {}, "aux": ["VIX"]},
    {"name": "VIX_SKIP_30",    "desc": "Skip betting entirely when VIX > 30 (extreme regime)",
     "fn": strat_vix_skip_30,  "args": {}, "aux": ["VIX"]},
    {"name": "VIX_ZSCORE",     "desc": "Halve when 60-day VIX z-score > +1 (regime-shift detector)",
     "fn": strat_vix_zscore,   "args": {"window": 60}, "aux": ["VIX"]},
    {"name": "VIX_TERM",       "desc": "Halve when VIX9D > VIX (backwardation = near-term panic)",
     "fn": strat_vix_term,     "args": {}, "aux": ["VIX", "VIX9D"]},

    # --- Tail-risk filter ---
    {"name": "SKEW_AWARE",     "desc": "Halve when SKEW > 140 (elevated tail risk)",
     "fn": strat_skew,         "args": {"threshold": 140}, "aux": ["SKEW"]},

    # --- Cross-asset filters ---
    {"name": "TLT_FILTER",     "desc": "Halve when TLT was up >0.5% yesterday (flight to safety)",
     "fn": strat_tlt_filter,   "args": {"threshold": 0.005}, "aux": ["TLT"]},
    {"name": "GLD_FILTER",     "desc": "Halve when GLD was up >0.5% yesterday (safe-haven bid)",
     "fn": strat_gld_filter,   "args": {"threshold": 0.005}, "aux": ["GLD"]},
    {"name": "DXY_FILTER",     "desc": "Halve when UUP (dollar) was up >0.3% yesterday",
     "fn": strat_dxy_filter,   "args": {"threshold": 0.003}, "aux": ["UUP"]},
    {"name": "HYG_FILTER",     "desc": "Halve when HYG was DOWN >0.5% yesterday (credit stress)",
     "fn": strat_hyg_filter,   "args": {"threshold": -0.005}, "aux": ["HYG"]},
    {"name": "MULTI_RISK",     "desc": "Halve when 2+ of {VIX>25, TLT up, GLD up, UUP up} trigger",
     "fn": strat_multi_risk,   "args": {}, "aux": ["VIX", "TLT", "GLD", "UUP"]},

    # --- Smart cap rules ---
    {"name": "CAP_LOW_VIX",    "desc": "Cap only escalates when VIX < 25 (no doubling in panic)",
     "fn": strat_cap_low_vix,  "args": {"vix_thresh": 25}, "aux": ["VIX"]},
    {"name": "CAP_MAG_ONLY",   "desc": "Cap only escalates after Down with return <= -0.5%",
     "fn": strat_cap_mag_only, "args": {"mag_thresh": -0.005}, "aux": []},

    # --- Selective entries (Markov-based) ---
    {"name": "SEL_3D_56",      "desc": "Bet $100 only when 3-day P(Up|state) >= 56% (selective + cap)",
     "fn": strat_sel_3d_pure,  "args": {"threshold": 0.56}, "aux": []},

    # --- Combinations ---
    {"name": "SEL_2D_VIX_SOFT","desc": "2-day P(Up)>=55% + graduated VIX scaling + cap",
     "fn": strat_sel_2d_vix_soft, "args": {"threshold": 0.55}, "aux": ["VIX"]},
    {"name": "SEL_3D_VIX_SOFT","desc": "3-day P(Up)>=55% + graduated VIX scaling + cap",
     "fn": strat_sel_3d_vix_soft, "args": {"threshold": 0.55}, "aux": ["VIX"]},
    {"name": "SMART_MULTI",    "desc": "3-day selective + multi-risk halving + low-VIX-only cap escalation",
     "fn": strat_smart_multi,  "args": {"threshold": 0.55}, "aux": ["VIX", "TLT", "GLD", "UUP"]},
]


# ============ Data loading ============

def get_aux_data(start, end):
    """Fetch all auxiliary tickers. Returns dict[name] -> close series, plus
    a 'rets' dict for the ones we'll use as return signals."""
    aux = {}
    aux_rets = {}
    for label, ticker in AUX_TICKERS.items():
        try:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            close = df["Close"].squeeze()
            if isinstance(close, pd.DataFrame) or len(close) == 0:
                print(f"  [warn] {label} ({ticker}): no/odd data; skipping")
                continue
            aux[label] = close
            aux_rets[label] = close.pct_change().dropna()
            print(f"  {label} ({ticker}): {len(close)} obs")
        except Exception as e:
            print(f"  [warn] {label} ({ticker}): {e}")
    return aux, aux_rets


def get_market_data():
    """Returns market data + aux data."""
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    print(f"Window: {start.date()} -> {end.date()}")

    markets = {}
    for name, ticker in TICKERS.items():
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        close = df["Close"].squeeze()
        rets = close.pct_change().dropna()
        states = mk.label(rets)
        markets[name] = {"ticker": ticker, "close": close, "rets": rets, "states": states}
        print(f"  {name}: {len(states)} obs")

    print("Auxiliary data:")
    aux, aux_rets = get_aux_data(start, end)

    return markets, aux, aux_rets, start, end


# ============ Run experiments ============

def run_all(markets, aux, aux_rets):
    """Run all strategies on each market. Returns dict[market][strategy] = metrics."""
    results = {}
    for name, data in markets.items():
        rets, states = data["rets"], data["states"]
        market_results = {}
        for strat in STRATEGY_REGISTRY:
            args = dict(strat["args"])
            # Inject required aux data
            for aux_name in strat["aux"]:
                if aux_name in {"VIX", "VIX9D", "SKEW"}:
                    if aux_name in aux:
                        args[aux_name.lower()] = aux[aux_name]
                    else:
                        # missing aux; mark as N/A
                        args = None
                        break
                else:
                    # Other auxiliaries used as returns
                    key = f"{aux_name.lower()}_rets"
                    if aux_name in aux_rets:
                        args[key] = aux_rets[aux_name]
                    else:
                        args = None
                        break
            if args is None:
                market_results[strat["name"]] = None  # N/A
                continue
            try:
                market_results[strat["name"]] = strat["fn"](rets, states, **args)
            except Exception as e:
                print(f"  [error] {name} / {strat['name']}: {e}")
                market_results[strat["name"]] = None
        results[name] = market_results
    return results


# ============ Winner detection ============

def classify(results, baseline_name="BASELINE"):
    """Tag each strategy per market.

    Returns dict[market][strat] = {
        "sharpe_win": bool — Sharpe > baseline
        "triple_win": bool — beats on WR AND Cum AND |DD|
    }
    """
    tags = {}
    for market, strats in results.items():
        base = strats[baseline_name]
        market_tags = {}
        for name, m in strats.items():
            if m is None:
                market_tags[name] = {"sharpe_win": False, "triple_win": False, "na": True}
                continue
            if name == baseline_name:
                market_tags[name] = {"sharpe_win": False, "triple_win": False, "na": False}
                continue
            sharpe_win = m["sharpe"] > base["sharpe"]
            triple_win = (
                m["win_rate"] > base["win_rate"]
                and m["cum_pnl"] > base["cum_pnl"]
                and abs(m["max_dd"]) < abs(base["max_dd"])
            )
            market_tags[name] = {"sharpe_win": sharpe_win, "triple_win": triple_win, "na": False}
        tags[market] = market_tags
    return tags


# ============ Sheet writer ============

def _set_widths(ws, widths):
    for i, w in enumerate(widths):
        ws.column_dimensions[get_column_letter(i + 1)].width = w


def _title_row(ws, row, start_col, end_col, value, font, fill=None, height=22):
    cell = ws.cell(row=row, column=start_col, value=value)
    cell.font = font
    cell.alignment = ALIGN_CENTER
    if fill:
        cell.fill = fill
    ws.merge_cells(start_row=row, start_column=start_col, end_row=row, end_column=end_col)
    ws.row_dimensions[row].height = height


def _write_strategy_defs(ws, start_row, end_col):
    row = start_row
    _title_row(ws, row, 1, end_col, "Strategy Definitions", FONT_TABLE_TITLE, FILL_LIGHT_BLUE, 18)
    row += 1
    ws.cell(row=row, column=1, value="Strategy").font = FONT_COL_HEADER
    ws.cell(row=row, column=1).fill = FILL_LIGHTER_BLUE
    ws.cell(row=row, column=1).alignment = ALIGN_LEFT
    ws.cell(row=row, column=1).border = BORDER_CELL
    ws.cell(row=row, column=2, value="Description").font = FONT_COL_HEADER
    ws.cell(row=row, column=2).fill = FILL_LIGHTER_BLUE
    ws.cell(row=row, column=2).alignment = ALIGN_LEFT
    ws.cell(row=row, column=2).border = BORDER_CELL
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
    row += 1
    for i, strat in enumerate(STRATEGY_REGISTRY):
        band = FILL_BAND if i % 2 == 1 else None
        is_baseline = strat["name"] == "BASELINE"
        label_font = Font(name="Calibri", size=10, bold=True, color=mk.NAVY) if is_baseline else FONT_LABEL
        for col, val, fnt in [(1, strat["name"], label_font), (2, strat["desc"], FONT_DATA)]:
            cell = ws.cell(row=row, column=col, value=val)
            cell.font = fnt
            cell.alignment = ALIGN_LEFT
            cell.border = BORDER_CELL
            if band:
                cell.fill = band
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
        row += 1
    return row + 1


def _write_market_results(ws, start_row, market_name, ticker, strats, tags, end_col):
    """Write per-market table, sorted by Sharpe descending. Highlight Sharpe wins."""
    row = start_row
    _title_row(ws, row, 1, end_col, f"{market_name}   ({ticker})",
               FONT_MARKET_HEADER, FILL_NAVY, 22)
    row += 1

    headers = ["Strategy", "# Trades", "Win Rate", "Cum Return",
               "Max Drawdown", "Sharpe Ratio", "Δ Sharpe"]
    for j, h in enumerate(headers):
        cell = ws.cell(row=row, column=j + 1, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
        cell.border = BORDER_CELL
    row += 1

    base = strats["BASELINE"]
    base_sh = base["sharpe"]

    # Sort: BASELINE first, then by Sharpe descending (None/NA at bottom)
    def sort_key(item):
        name, m = item
        if name == "BASELINE":
            return (-1, 0)
        if m is None:
            return (2, 0)
        return (0, -m["sharpe"])

    sorted_strats = sorted(strats.items(), key=sort_key)

    for i, (name, m) in enumerate(sorted_strats):
        if m is None:
            cell = ws.cell(row=row, column=1, value=name)
            cell.font = FONT_LABEL
            cell.alignment = ALIGN_LEFT
            cell.border = BORDER_CELL
            cell2 = ws.cell(row=row, column=2, value="(N/A — missing aux data)")
            cell2.font = FONT_DATA
            cell2.alignment = ALIGN_LEFT
            cell2.border = BORDER_CELL
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
            row += 1
            continue
        t = tags[name]
        sharpe_win = t["sharpe_win"]
        triple_win = t["triple_win"]
        is_baseline = name == "BASELINE"
        band = FILL_BAND if (i % 2 == 1 and not sharpe_win and not triple_win) else None
        if triple_win:
            fill = FILL_WIN
            lf, df = FONT_WIN_LABEL, FONT_WIN_DATA
        elif sharpe_win:
            fill = FILL_SH
            lf, df = FONT_SH_LABEL, FONT_SH_DATA
        elif is_baseline:
            fill = None
            lf = Font(name="Calibri", size=10, bold=True, color=mk.NAVY)
            df = Font(name="Calibri", size=10, bold=True, color=mk.NAVY)
        else:
            fill = band
            lf, df = FONT_LABEL, FONT_DATA

        d_sharpe = m["sharpe"] - base_sh if not is_baseline else 0.0
        cells = [
            (1, name, None, ALIGN_LEFT, lf),
            (2, m["n_trades"], FMT_INT, ALIGN_RIGHT, df),
            (3, m["win_rate"] / 100, FMT_PCT, ALIGN_RIGHT, df),
            (4, m["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (5, m["max_dd"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (6, m["sharpe"], FMT_RATIO, ALIGN_RIGHT, df),
            (7, "" if is_baseline else f"{d_sharpe:+.2f}", None, ALIGN_RIGHT, df),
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


def _write_summary(ws, start_row, end_col, results, tags):
    """Best-Sharpe-per-market + triple-winner counts."""
    row = start_row
    _title_row(ws, row, 1, end_col,
               "Sharpe Leaderboard  —  best Sharpe per market (cap escalation reset on win)",
               FONT_TABLE_TITLE, FILL_LIGHT_BLUE, 20)
    row += 1
    headers = ["Market", "Best Strategy", "Sharpe", "Δ vs Baseline", "WR", "Cum P&L", "Max DD"]
    for j, h in enumerate(headers):
        cell = ws.cell(row=row, column=j + 1, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
        cell.border = BORDER_CELL
    row += 1

    for i, (market, strats) in enumerate(results.items()):
        base = strats["BASELINE"]
        band = FILL_BAND if i % 2 == 1 else None
        # Find max Sharpe (excluding N/A)
        valid = [(n, m) for n, m in strats.items() if m is not None]
        best = max(valid, key=lambda x: x[1]["sharpe"])
        bn, bm = best
        d = bm["sharpe"] - base["sharpe"]
        is_improve = d > 0
        fill = FILL_SH if is_improve else band
        lf = FONT_SH_LABEL if is_improve else FONT_LABEL
        df = FONT_SH_DATA if is_improve else FONT_DATA
        cells = [
            (1, market, None, ALIGN_LEFT, lf),
            (2, bn, None, ALIGN_LEFT, df),
            (3, bm["sharpe"], FMT_RATIO, ALIGN_RIGHT, df),
            (4, f"{d:+.2f}", None, ALIGN_RIGHT, df),
            (5, bm["win_rate"] / 100, FMT_PCT, ALIGN_RIGHT, df),
            (6, bm["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (7, bm["max_dd"], FMT_DOLLAR, ALIGN_RIGHT, df),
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


def append_iterations_sharpe_sheet(xlsx_path, markets, results, tags, start, end):
    wb = load_workbook(xlsx_path)
    sheet_name = "Iterations Sharpe"
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]
    ws = wb.create_sheet(sheet_name)
    ws.sheet_view.showGridLines = False

    end_col = 7
    _set_widths(ws, [22, 50, 14, 16, 18, 14, 12])

    # Top header
    _title_row(ws, 1, 1, end_col,
               "STRATEGY ITERATIONS   —   Sharpe Focused  (base $100 / cap $200 fixed)",
               FONT_TITLE, height=28)
    _title_row(ws, 2, 1, end_col,
               "Primary KPI: Sharpe Ratio. Aux data: VIX, VIX9D, SKEW, TLT, GLD, HYG, UUP, TNX.",
               FONT_SUBTITLE, height=18)
    gen = pd.Timestamp.today().strftime("%Y-%m-%d")
    _title_row(ws, 3, 1, end_col,
               f"Window: {start.date()} -> {end.date()}    |    Generated: {gen}    |    "
               f"1:1 binary payout, no costs. Blue rows beat baseline Sharpe; green rows beat WR+Cum+|DD|.",
               FONT_META, height=14)

    row = 5
    row = _write_summary(ws, row, end_col, results, tags)
    row = _write_strategy_defs(ws, row, end_col)

    for market_name, market_strats in results.items():
        ticker = next((t for n, t in TICKERS.items() if n == market_name), "^?")
        row = _write_market_results(ws, row, market_name, ticker,
                                    market_strats, tags[market_name], end_col)

    # Footer
    footer_row = ws.max_row + 2
    cell = ws.cell(
        row=footer_row, column=1,
        value=("Notes: All strategies use $100 base bet / $200 cap. Bet sizing is the only "
               "lever to influence Sharpe within this constraint. Blue highlight = beats "
               "baseline Sharpe; green highlight = also beats baseline on Win Rate AND Cumulative "
               "Return AND |Max DD|. Within each market, strategies are sorted by Sharpe descending."),
    )
    cell.font = FONT_FOOTER
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.merge_cells(start_row=footer_row, start_column=1, end_row=footer_row, end_column=end_col)
    ws.row_dimensions[footer_row].height = 50

    ws.freeze_panes = "A5"
    wb.save(xlsx_path)


# ============ Main ============

def main():
    print("Loading data...")
    markets, aux, aux_rets, start, end = get_market_data()
    print()

    print("Running strategies...")
    results = run_all(markets, aux, aux_rets)
    tags = classify(results)
    print()

    # Print per-market Sharpe leaderboard
    for market, strats in results.items():
        base = strats["BASELINE"]
        print(f"=== {market} (baseline Sharpe={base['sharpe']:.2f}) ===")
        sorted_strats = sorted(
            [(n, m) for n, m in strats.items() if m is not None],
            key=lambda x: -x[1]["sharpe"],
        )
        for n, m in sorted_strats[:8]:
            t = tags[market][n]
            tag = ""
            if t["triple_win"]: tag = "★TRIPLE"
            elif t["sharpe_win"]: tag = "↑Sharpe"
            elif n == "BASELINE": tag = "[base]"
            print(f"  {n:<20} Sharpe={m['sharpe']:.2f}  WR={m['win_rate']:.2f}%  "
                  f"Cum=${m['cum_pnl']:>+9,.0f}  DD=${m['max_dd']:>+8,.0f}  {tag}")
        # Show NA strategies
        nas = [n for n, m in strats.items() if m is None]
        if nas:
            print(f"  N/A: {nas}")
        print()

    print(f"Writing to {XLSX_PATH}...")
    append_iterations_sharpe_sheet(XLSX_PATH, markets, results, tags, start, end)
    print("Done.")


if __name__ == "__main__":
    main()
