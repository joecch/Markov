"""Strategy iteration experiments.

Goal: improve upon the "Every Day cap $200" baseline on three criteria
simultaneously — higher Win Rate, higher Cumulative Return, lower Max Drawdown.

This script:
  1. Pulls market data (TICKERS from cfg/config.json) plus VIX
  2. Tests many candidate strategy variants on each market
  3. Identifies strategies that beat the baseline on all 3 criteria
  4. Appends an "Iterations" sheet to markov_results.xlsx without modifying
     any existing sheet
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

import markov as mk

# ============ Constants ============

CFG = json.loads((Path(__file__).parent / "cfg" / "config.json").read_text())
TICKERS = CFG["tickers"]
YEARS = CFG["years"]
BASE_BET = CFG["base_bet"]
CAP_BET = CFG["cap_bet"]
TRADING_DAYS = CFG["trading_days"]
VIX_TICKER = CFG.get("vix_ticker", "^VIX")

PROJECT_DIR = Path(__file__).parent
XLSX_PATH = PROJECT_DIR / "markov_results.xlsx"

# Reuse styling from markov.py
FONT_TITLE = mk.FONT_TITLE
FONT_SUBTITLE = mk.FONT_SUBTITLE
FONT_META = mk.FONT_META
FONT_MARKET_HEADER = mk.FONT_MARKET_HEADER
FONT_TABLE_TITLE = mk.FONT_TABLE_TITLE
FONT_COL_HEADER = mk.FONT_COL_HEADER
FONT_LABEL = mk.FONT_LABEL
FONT_DATA = mk.FONT_DATA
FONT_FOOTER = mk.FONT_FOOTER
FILL_NAVY = mk.FILL_NAVY
FILL_LIGHT_BLUE = mk.FILL_LIGHT_BLUE
FILL_LIGHTER_BLUE = mk.FILL_LIGHTER_BLUE
FILL_BAND = mk.FILL_BAND
BORDER_CELL = mk.BORDER_CELL
ALIGN_CENTER = mk.ALIGN_CENTER
ALIGN_LEFT = mk.ALIGN_LEFT
ALIGN_RIGHT = mk.ALIGN_RIGHT
FMT_DOLLAR = mk.FMT_DOLLAR
FMT_PCT = mk.FMT_PCT
FMT_INT = mk.FMT_INT
FMT_RATIO = mk.FMT_RATIO

# Winner highlight (green)
WIN_GREEN = "217346"
WIN_BG = "E2EFDA"
FONT_WIN_LABEL = Font(name="Calibri", size=10, bold=True, color=WIN_GREEN)
FONT_WIN_DATA = Font(name="Calibri", size=10, bold=True, color=WIN_GREEN)
FILL_WIN = PatternFill("solid", fgColor=WIN_BG)


# ============ Helper: 3-day Markov matrix ============

def third_order(states: np.ndarray) -> pd.DataFrame:
    """3-day transition matrix. P(s_t | s_t-1, s_t-2, s_t-3)."""
    if len(states) < 4:
        return pd.DataFrame()
    triples = [
        f"{a},{b},{c}"
        for a, b, c in zip(states[:-3], states[1:-2], states[2:-1])
    ]
    nxt = states[3:]
    counts = pd.crosstab(
        pd.Series(triples, name="from"),
        pd.Series(nxt, name="to"),
    )
    return counts.div(counts.sum(axis=1), axis=0)


# ============ Strategy implementations ============

def strat_baseline(rets, states, **kwargs):
    """Every Day cap $200 — current baseline (post-loss escalation)."""
    return mk.backtest_every_day_cap_v2(rets, states)


def strat_sel_2d(rets, states, threshold=0.55, **kwargs):
    """Bet $100 flat only when 2-day P(Up|state) >= threshold."""
    m2d = mk.second_order(states)
    daily_pnl = np.zeros(len(rets))
    trades = []
    for t in range(2, len(rets)):
        key = f"{states[t-2]},{states[t-1]}"
        if key not in m2d.index or m2d.loc[key, "Up"] < threshold:
            continue
        pnl = BASE_BET if states[t] == "Up" else -BASE_BET
        daily_pnl[t] = pnl
        trades.append(pnl)
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_sel_2d_wf(rets, states, threshold=0.55, warmup=252, **kwargs):
    """Walk-forward 2-day selective: recompute matrix each day using only past."""
    daily_pnl = np.zeros(len(rets))
    trades = []
    for t in range(max(warmup, 2), len(rets)):
        past = states[:t]
        m2d = mk.second_order(past)
        key = f"{states[t-2]},{states[t-1]}"
        if key not in m2d.index or m2d.loc[key, "Up"] < threshold:
            continue
        pnl = BASE_BET if states[t] == "Up" else -BASE_BET
        daily_pnl[t] = pnl
        trades.append(pnl)
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_sel_3d(rets, states, threshold=0.55, **kwargs):
    """Bet $100 flat only when 3-day P(Up|state) >= threshold."""
    m3d = third_order(states)
    daily_pnl = np.zeros(len(rets))
    trades = []
    for t in range(3, len(rets)):
        key = f"{states[t-3]},{states[t-2]},{states[t-1]}"
        if key not in m3d.index or m3d.loc[key, "Up"] < threshold:
            continue
        pnl = BASE_BET if states[t] == "Up" else -BASE_BET
        daily_pnl[t] = pnl
        trades.append(pnl)
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_sel_2d_cap(rets, states, threshold=0.55, **kwargs):
    """2-day selective + post-loss $200 cap."""
    m2d = mk.second_order(states)
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(2, len(rets)):
        key = f"{states[t-2]},{states[t-1]}"
        if key not in m2d.index or m2d.loc[key, "Up"] < threshold:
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


def strat_sel_3d_cap(rets, states, threshold=0.56, **kwargs):
    """3-day selective + post-loss $200 cap."""
    m3d = third_order(states)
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


def strat_mag_cap(rets, states, mag_thresh=-0.005, **kwargs):
    """Every day; $200 cap escalates only after Down with |return| >= mag_thresh."""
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


def strat_vix_half(rets, states, vix_close, threshold=25, **kwargs):
    """Every Day cap $200, but halve bet when VIX > threshold."""
    vix_a = vix_close.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(len(rets)):
        v = vix_a.iloc[t]
        scale = 0.5 if (pd.notna(v) and v > threshold) else 1.0
        size = current_bet * scale
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            current_bet = BASE_BET
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            current_bet = CAP_BET
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_kelly_ish(rets, states, scale=5, **kwargs):
    """Bet size = $100 * max(0, 2P(Up|2d)-1) * scale, capped at $200."""
    m2d = mk.second_order(states)
    daily_pnl = np.zeros(len(rets))
    trades = []
    for t in range(2, len(rets)):
        key = f"{states[t-2]},{states[t-1]}"
        if key not in m2d.index:
            continue
        kelly_f = 2 * m2d.loc[key, "Up"] - 1
        if kelly_f <= 0:
            continue
        size = min(BASE_BET * kelly_f * scale, CAP_BET)
        if size < 10:
            continue
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
        else:
            daily_pnl[t] = -size
            trades.append(-size)
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_tiered(rets, states, tiers=(100, 200, 400), **kwargs):
    """Bet escalates with consecutive losses: tier per loss streak."""
    daily_pnl = np.zeros(len(rets))
    trades = []
    loss_streak = 0
    for t in range(len(rets)):
        size = tiers[min(loss_streak, len(tiers) - 1)]
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            loss_streak = 0
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            loss_streak += 1
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_top_state(rets, states, **kwargs):
    """Bet only on the single highest-P(Up) 2-day state, with cap escalation."""
    m2d = mk.second_order(states)
    best_state = m2d["Up"].idxmax()
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = BASE_BET
    for t in range(2, len(rets)):
        key = f"{states[t-2]},{states[t-1]}"
        if key != best_state:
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


def strat_sel_kelly(rets, states, threshold=0.55, scale=5, **kwargs):
    """2-day selective + Kelly sizing combo."""
    m2d = mk.second_order(states)
    daily_pnl = np.zeros(len(rets))
    trades = []
    for t in range(2, len(rets)):
        key = f"{states[t-2]},{states[t-1]}"
        if key not in m2d.index:
            continue
        p_up = m2d.loc[key, "Up"]
        if p_up < threshold:
            continue
        kelly_f = 2 * p_up - 1
        size = min(BASE_BET * kelly_f * scale, CAP_BET)
        if size < 10:
            continue
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
        else:
            daily_pnl[t] = -size
            trades.append(-size)
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


# --- Round 2: scaled-up selective + VIX hybrids ---

def strat_sel_sized(
    rets, states, threshold=0.55, order=2, base=200, cap=400, **kwargs
):
    """Selective entry (2-day or 3-day) + post-loss cap, with configurable base/cap."""
    matrix = mk.second_order(states) if order == 2 else third_order(states)
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = base
    start_t = order
    for t in range(start_t, len(rets)):
        if order == 2:
            key = f"{states[t-2]},{states[t-1]}"
        else:
            key = f"{states[t-3]},{states[t-2]},{states[t-1]}"
        if key not in matrix.index or matrix.loc[key, "Up"] < threshold:
            continue
        if states[t] == "Up":
            daily_pnl[t] = current_bet
            trades.append(current_bet)
            current_bet = base
        else:
            daily_pnl[t] = -current_bet
            trades.append(-current_bet)
            current_bet = cap
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_sel_vix(
    rets, states, vix_close, threshold=0.55, order=2,
    base=100, cap=200, vix_thresh=25, **kwargs
):
    """Selective entry + post-loss cap + VIX-aware sizing (halve when VIX high)."""
    matrix = mk.second_order(states) if order == 2 else third_order(states)
    vix_a = vix_close.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = base
    start_t = order
    for t in range(start_t, len(rets)):
        if order == 2:
            key = f"{states[t-2]},{states[t-1]}"
        else:
            key = f"{states[t-3]},{states[t-2]},{states[t-1]}"
        if key not in matrix.index or matrix.loc[key, "Up"] < threshold:
            continue
        v = vix_a.iloc[t]
        scale = 0.5 if (pd.notna(v) and v > vix_thresh) else 1.0
        size = current_bet * scale
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            current_bet = base
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            current_bet = cap
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def strat_vix_half_sized(rets, states, vix_close, threshold=25, base=200, cap=400, **kwargs):
    """Every Day with bigger base/cap; halve bet when VIX > threshold."""
    vix_a = vix_close.reindex(rets.index).ffill()
    daily_pnl = np.zeros(len(rets))
    trades = []
    current_bet = base
    for t in range(len(rets)):
        v = vix_a.iloc[t]
        scale = 0.5 if (pd.notna(v) and v > threshold) else 1.0
        size = current_bet * scale
        if states[t] == "Up":
            daily_pnl[t] = size
            trades.append(size)
            current_bet = base
        else:
            daily_pnl[t] = -size
            trades.append(-size)
            current_bet = cap
    return mk._compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


# ============ Strategy registry ============

STRATEGY_REGISTRY = [
    {"name": "BASELINE",       "desc": "Every Day cap $200 (post-loss escalation) — current baseline",
     "fn": strat_baseline,     "args": {}, "needs_vix": False},
    {"name": "SEL_2D_55",      "desc": "Bet $100 flat only when 2-day P(Up|state) >= 55% (in-sample)",
     "fn": strat_sel_2d,       "args": {"threshold": 0.55}, "needs_vix": False},
    {"name": "SEL_2D_57",      "desc": "Bet $100 flat only when 2-day P(Up|state) >= 57% (more selective)",
     "fn": strat_sel_2d,       "args": {"threshold": 0.57}, "needs_vix": False},
    {"name": "SEL_2D_WF_55",   "desc": "Walk-forward 2-day selective P(Up) >= 55% (no look-ahead)",
     "fn": strat_sel_2d_wf,    "args": {"threshold": 0.55, "warmup": 252}, "needs_vix": False},
    {"name": "SEL_3D_55",      "desc": "Bet $100 flat only when 3-day P(Up|state) >= 55%",
     "fn": strat_sel_3d,       "args": {"threshold": 0.55}, "needs_vix": False},
    {"name": "TOP_STATE",      "desc": "Bet only on highest-P(Up) 2-day state per market + cap escalation",
     "fn": strat_top_state,    "args": {}, "needs_vix": False},
    {"name": "MAG_CAP",        "desc": "Every day; $200 cap only escalates after Down with return <= -0.5%",
     "fn": strat_mag_cap,      "args": {"mag_thresh": -0.005}, "needs_vix": False},
    {"name": "VIX_HALF",       "desc": "Every Day cap $200, halve bet size when VIX > 25 (vol-aware)",
     "fn": strat_vix_half,     "args": {"threshold": 25}, "needs_vix": True},
    {"name": "KELLY_ISH",      "desc": "Bet size scales with 2-day P(Up): $100*max(0,2p-1)*5, capped $200",
     "fn": strat_kelly_ish,    "args": {"scale": 5}, "needs_vix": False},
    {"name": "TIERED",         "desc": "Tier cap: $100 -> $200 -> $400 per consecutive loss",
     "fn": strat_tiered,       "args": {"tiers": (100, 200, 400)}, "needs_vix": False},
    {"name": "SEL_2D_CAP_55",  "desc": "2-day P(Up)>=55% selective entry + post-loss $200 cap",
     "fn": strat_sel_2d_cap,   "args": {"threshold": 0.55}, "needs_vix": False},
    {"name": "SEL_2D_CAP_57",  "desc": "2-day P(Up)>=57% selective entry + post-loss $200 cap",
     "fn": strat_sel_2d_cap,   "args": {"threshold": 0.57}, "needs_vix": False},
    {"name": "SEL_3D_CAP_56",  "desc": "3-day P(Up)>=56% selective entry + post-loss $200 cap",
     "fn": strat_sel_3d_cap,   "args": {"threshold": 0.56}, "needs_vix": False},
    {"name": "SEL_KELLY",      "desc": "2-day P(Up)>=55% selective entry + Kelly sizing",
     "fn": strat_sel_kelly,    "args": {"threshold": 0.55, "scale": 5}, "needs_vix": False},
    # --- Round 2 ---
    {"name": "SEL_2D_CAP_2X",  "desc": "2-day P(Up)>=55% + cap, doubled sizing: $200 base / $400 cap",
     "fn": strat_sel_sized,    "args": {"threshold": 0.55, "order": 2, "base": 200, "cap": 400}, "needs_vix": False},
    {"name": "SEL_3D_CAP_2X",  "desc": "3-day P(Up)>=56% + cap, doubled sizing: $200 base / $400 cap",
     "fn": strat_sel_sized,    "args": {"threshold": 0.56, "order": 3, "base": 200, "cap": 400}, "needs_vix": False},
    {"name": "SEL_3D_CAP_3X",  "desc": "3-day P(Up)>=56% + cap, tripled sizing: $300 base / $600 cap",
     "fn": strat_sel_sized,    "args": {"threshold": 0.56, "order": 3, "base": 300, "cap": 600}, "needs_vix": False},
    {"name": "VIX_HALF_2X",    "desc": "Every Day cap doubled ($200/$400), halve bet when VIX > 25",
     "fn": strat_vix_half_sized, "args": {"threshold": 25, "base": 200, "cap": 400}, "needs_vix": True},
    {"name": "SEL_2D_VIX",     "desc": "2-day P(Up)>=55% + cap + halve when VIX > 25",
     "fn": strat_sel_vix,      "args": {"threshold": 0.55, "order": 2, "base": 100, "cap": 200, "vix_thresh": 25}, "needs_vix": True},
    {"name": "SEL_3D_VIX_2X",  "desc": "3-day P(Up)>=56% + cap, $200/$400 sizing + halve when VIX > 25",
     "fn": strat_sel_vix,      "args": {"threshold": 0.56, "order": 3, "base": 200, "cap": 400, "vix_thresh": 25}, "needs_vix": True},
    # --- Round 3: refined sizing + VIX hybrids ---
    {"name": "SEL_3D_VIX_3X",  "desc": "3-day P(Up)>=56% + cap, $300/$600 sizing + halve when VIX > 25",
     "fn": strat_sel_vix,      "args": {"threshold": 0.56, "order": 3, "base": 300, "cap": 600, "vix_thresh": 25}, "needs_vix": True},
    {"name": "SEL_3D_VIX_2.5X", "desc": "3-day P(Up)>=56% + cap, $250/$500 sizing + halve when VIX > 25",
     "fn": strat_sel_vix,      "args": {"threshold": 0.56, "order": 3, "base": 250, "cap": 500, "vix_thresh": 25}, "needs_vix": True},
    {"name": "VIX_HALF_1.5X",  "desc": "Every Day, $150/$300 sizing + halve when VIX > 25",
     "fn": strat_vix_half_sized, "args": {"threshold": 25, "base": 150, "cap": 300}, "needs_vix": True},
    {"name": "SEL_3D_CAP_2.5X", "desc": "3-day P(Up)>=56% + cap, $250/$500 sizing (no VIX)",
     "fn": strat_sel_sized,    "args": {"threshold": 0.56, "order": 3, "base": 250, "cap": 500}, "needs_vix": False},
    # --- Round 4: SPX-focused tuning ---
    {"name": "SEL_3D_VIX_3.5X","desc": "3-day P(Up)>=56% + cap, $350/$700 sizing + halve when VIX > 25",
     "fn": strat_sel_vix,      "args": {"threshold": 0.56, "order": 3, "base": 350, "cap": 700, "vix_thresh": 25}, "needs_vix": True},
    {"name": "SEL_2D_VIX_2X",  "desc": "2-day P(Up)>=55% + cap, $200/$400 sizing + halve when VIX > 25",
     "fn": strat_sel_vix,      "args": {"threshold": 0.55, "order": 2, "base": 200, "cap": 400, "vix_thresh": 25}, "needs_vix": True},
    {"name": "SEL_2D_VIX_2.5X","desc": "2-day P(Up)>=55% + cap, $250/$500 sizing + halve when VIX > 25",
     "fn": strat_sel_vix,      "args": {"threshold": 0.55, "order": 2, "base": 250, "cap": 500, "vix_thresh": 25}, "needs_vix": True},
    {"name": "VIX_HALF_1.7X",  "desc": "Every Day, $170/$340 sizing + halve when VIX > 25",
     "fn": strat_vix_half_sized, "args": {"threshold": 25, "base": 170, "cap": 340}, "needs_vix": True},
]


# ============ Data loading ============

def get_market_data():
    """Returns dict {name: {'close','rets','states','ticker'}} + '_VIX': {'close'}."""
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    print(f"Window: {start.date()} -> {end.date()}")

    result = {}
    for name, ticker in TICKERS.items():
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        close = df["Close"].squeeze()
        rets = close.pct_change().dropna()
        states = mk.label(rets)
        result[name] = {"ticker": ticker, "close": close, "rets": rets, "states": states}
        print(f"  {name}: {len(states)} obs")

    vix_df = yf.download(VIX_TICKER, start=start, end=end, progress=False, auto_adjust=True)
    result["_VIX"] = {"close": vix_df["Close"].squeeze()}

    return result, start, end


# ============ Run experiments ============

def run_all(market_data):
    """Run all strategies on each market."""
    results = {}
    vix_close = market_data["_VIX"]["close"]
    for name, data in market_data.items():
        if name == "_VIX":
            continue
        rets, states = data["rets"], data["states"]
        market_results = {}
        for strat in STRATEGY_REGISTRY:
            args = dict(strat["args"])
            if strat["needs_vix"]:
                args["vix_close"] = vix_close
            market_results[strat["name"]] = strat["fn"](rets, states, **args)
        results[name] = market_results
    return results


def find_winners(results, baseline_name="BASELINE"):
    """Strategies that beat baseline on Win Rate AND Cum Return AND have lower |Max DD|."""
    winners = {}
    for market, strategies in results.items():
        base = strategies[baseline_name]
        winners[market] = []
        for name, m in strategies.items():
            if name == baseline_name:
                continue
            if (m["win_rate"] > base["win_rate"]
                    and m["cum_pnl"] > base["cum_pnl"]
                    and abs(m["max_dd"]) < abs(base["max_dd"])):
                winners[market].append(name)
    return winners


# ============ Sheet writer ============

def _set_widths(ws, n_cols, widths):
    for i, w in enumerate(widths):
        ws.column_dimensions[get_column_letter(i + 1)].width = w


def _write_title(ws, row, col, end_col, value, font, fill=None, height=22):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font = font
    cell.alignment = ALIGN_CENTER
    if fill:
        cell.fill = fill
    ws.merge_cells(start_row=row, start_column=col, end_row=row, end_column=end_col)
    ws.row_dimensions[row].height = height


def _write_strategy_definitions(ws, start_row, end_col):
    row = start_row
    _write_title(ws, row, 1, end_col, "Strategy Definitions",
                 FONT_TABLE_TITLE, FILL_LIGHT_BLUE, height=18)
    row += 1
    # Header: Strategy | Description (merged across B..end_col)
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
        name_cell = ws.cell(row=row, column=1, value=strat["name"])
        name_cell.font = label_font
        name_cell.alignment = ALIGN_LEFT
        name_cell.border = BORDER_CELL
        if band:
            name_cell.fill = band
        desc_cell = ws.cell(row=row, column=2, value=strat["desc"])
        desc_cell.font = FONT_DATA
        desc_cell.alignment = ALIGN_LEFT
        desc_cell.border = BORDER_CELL
        if band:
            desc_cell.fill = band
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
        row += 1
    return row + 1  # blank spacer


def _write_market_results(ws, start_row, market_name, ticker, strategies, winners):
    row = start_row
    end_col = 7  # Strategy + 6 metric cols

    # Market header band
    _write_title(ws, row, 1, end_col, f"{market_name}   ({ticker})",
                 FONT_MARKET_HEADER, FILL_NAVY, height=22)
    row += 1

    # Column headers
    headers = ["Strategy", "# Trades", "Win Rate", "Avg P&L / Trade",
               "Cumulative Return", "Max Drawdown", "Sharpe Ratio"]
    for j, h in enumerate(headers):
        cell = ws.cell(row=row, column=j + 1, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
        cell.border = BORDER_CELL
    row += 1

    baseline = strategies["BASELINE"]
    for i, strat in enumerate(STRATEGY_REGISTRY):
        m = strategies[strat["name"]]
        is_winner = strat["name"] in winners
        is_baseline = strat["name"] == "BASELINE"
        band = FILL_BAND if (i % 2 == 1 and not is_winner) else None
        fill = FILL_WIN if is_winner else band

        if is_winner:
            lf, df = FONT_WIN_LABEL, FONT_WIN_DATA
        elif is_baseline:
            lf = Font(name="Calibri", size=10, bold=True, color=mk.NAVY)
            df = Font(name="Calibri", size=10, bold=True, color=mk.NAVY)
        else:
            lf, df = FONT_LABEL, FONT_DATA

        cells = [
            (1, strat["name"], None, ALIGN_LEFT, lf),
            (2, m["n_trades"], FMT_INT, ALIGN_RIGHT, df),
            (3, m["win_rate"] / 100, FMT_PCT, ALIGN_RIGHT, df),
            (4, m["avg_per_trade"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (5, m["cum_pnl"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (6, m["max_dd"], FMT_DOLLAR, ALIGN_RIGHT, df),
            (7, m["sharpe"], FMT_RATIO, ALIGN_RIGHT, df),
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


def _write_summary(ws, start_row, end_col, winners):
    row = start_row
    _write_title(ws, row, 1, end_col, "Winners Summary  —  strategies that beat BASELINE on Win Rate AND Cum Return AND lower |Max DD|",
                 FONT_TABLE_TITLE, FILL_LIGHT_BLUE, height=20)
    row += 1
    ws.cell(row=row, column=1, value="Market").font = FONT_COL_HEADER
    ws.cell(row=row, column=1).fill = FILL_LIGHTER_BLUE
    ws.cell(row=row, column=1).alignment = ALIGN_LEFT
    ws.cell(row=row, column=1).border = BORDER_CELL
    ws.cell(row=row, column=2, value="Strategies that improve all 3 criteria").font = FONT_COL_HEADER
    ws.cell(row=row, column=2).fill = FILL_LIGHTER_BLUE
    ws.cell(row=row, column=2).alignment = ALIGN_LEFT
    ws.cell(row=row, column=2).border = BORDER_CELL
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
    row += 1
    for i, (market, wins) in enumerate(winners.items()):
        band = FILL_BAND if i % 2 == 1 else None
        cell = ws.cell(row=row, column=1, value=market)
        cell.font = FONT_LABEL
        cell.alignment = ALIGN_LEFT
        cell.border = BORDER_CELL
        if band:
            cell.fill = band
        value = ", ".join(wins) if wins else "(none — baseline dominates)"
        cell2 = ws.cell(row=row, column=2, value=value)
        cell2.font = FONT_WIN_DATA if wins else FONT_DATA
        cell2.alignment = ALIGN_LEFT
        cell2.border = BORDER_CELL
        if wins:
            cell2.fill = FILL_WIN
        elif band:
            cell2.fill = band
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=end_col)
        row += 1
    return row + 1


def append_iterations_sheet(xlsx_path, results, winners, start, end):
    wb = load_workbook(xlsx_path)
    if "Iterations" in wb.sheetnames:
        del wb["Iterations"]
    ws = wb.create_sheet("Iterations")
    ws.sheet_view.showGridLines = False

    end_col = 7
    _set_widths(ws, end_col, [22, 50, 14, 16, 18, 20, 14])

    # Row 1 — main title
    _write_title(ws, 1, 1, end_col,
                 "STRATEGY ITERATIONS   —   Improvement Search over Baseline",
                 FONT_TITLE, height=28)
    # Row 2 — subtitle
    _write_title(ws, 2, 1, end_col,
                 "Criteria: improve Win Rate AND Cumulative Return AND lower |Max DD|",
                 FONT_SUBTITLE, height=18)
    # Row 3 — meta
    gen = pd.Timestamp.today().strftime("%Y-%m-%d")
    _write_title(ws, 3, 1, end_col,
                 f"Window: {start.date()} -> {end.date()}    |    Generated: {gen}    |    "
                 f"All strategies use $100 base / $200 cap, 1:1 binary payout, no costs.",
                 FONT_META, height=14)

    row = 5
    row = _write_summary(ws, row, end_col, winners)
    row = _write_strategy_definitions(ws, row, end_col)

    # Per-market detailed results
    for market_name, market_strats in results.items():
        # Find the ticker
        ticker = "^?"
        for sname, t in TICKERS.items():
            if sname == market_name:
                ticker = t
                break
        row = _write_market_results(ws, row, market_name, ticker,
                                     market_strats, winners[market_name])

    # Footer
    footer_row = ws.max_row + 2
    cell = ws.cell(
        row=footer_row, column=1,
        value=("Notes: Strategies marked in green beat the baseline on all 3 criteria. "
               "In-sample strategies (those without _WF suffix) use full-period matrix; "
               "SEL_2D_WF_55 is walk-forward and serves as out-of-sample honesty check. "
               "Source: Yahoo Finance via yfinance."),
    )
    cell.font = FONT_FOOTER
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.merge_cells(start_row=footer_row, start_column=1, end_row=footer_row, end_column=end_col)
    ws.row_dimensions[footer_row].height = 40

    ws.freeze_panes = "A5"
    wb.save(xlsx_path)


# ============ Main ============

def main():
    print("Loading data...")
    market_data, start, end = get_market_data()
    print(f"Loaded {len(market_data) - 1} markets + VIX")
    print()

    print("Running strategies...")
    results = run_all(market_data)
    print()

    winners = find_winners(results)
    print("Winners (beat baseline on all 3 criteria):")
    for market, wins in winners.items():
        print(f"  {market}: {wins if wins else '(none)'}")
    print()

    # Pretty-print to stdout
    for market, strategies in results.items():
        print(f"\n=== {market} ===")
        base = strategies["BASELINE"]
        print(f"  {'Strategy':<18}  {'#Tr':>5}  {'WR':>6}  {'AvgPL':>8}  {'Cum':>10}  {'MaxDD':>10}  {'Sharpe':>6}  Improves?")
        for name, m in strategies.items():
            wr = m["win_rate"]
            avg = m["avg_per_trade"]
            cum = m["cum_pnl"]
            dd = m["max_dd"]
            sh = m["sharpe"]
            tags = []
            if name != "BASELINE":
                if wr > base["win_rate"]: tags.append("WR+")
                if cum > base["cum_pnl"]: tags.append("Cum+")
                if abs(dd) < abs(base["max_dd"]): tags.append("DD-")
            tagstr = " ".join(tags) if tags else ("BASELINE" if name == "BASELINE" else "")
            print(f"  {name:<18}  {m['n_trades']:>5}  {wr:>5.2f}%  ${avg:>+7.2f}  ${cum:>+9,.0f}  ${dd:>+9,.0f}  {sh:>6.2f}  {tagstr}")

    print(f"\nWriting to {XLSX_PATH}...")
    append_iterations_sheet(XLSX_PATH, results, winners, start, end)
    print("Done.")


if __name__ == "__main__":
    main()
