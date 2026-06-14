"""4-way comparison: BASE_FLAT vs VIX_ZSCORE vs SIZE_UP vs COMBINED.

All strategies bet UP every day (long-only, 1:1 binary payout). They differ only
in bet SIZE:

  BASE_FLAT   : $100 every day.
  VIX_ZSCORE  : $50 when VIX 60-day z-score > +1 (halve), else $100.
  SIZE_UP     : $200 on days whose prior-3 sequence is D-U-D or D-D-D, else $100.
  COMBINED    : VIX has PRIORITY. If VIX z-score > +1 -> $50 (halve).
                Otherwise, $200 if the boost sequence matches, else $100.
                (i.e. only size up when VIX is below the halve criterion.)

Compares from all angles: overall PnL/ROI/Sharpe/MaxDD, train/val/test,
yearly PnL (esp. 2022), and the day-type composition of COMBINED.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CFG = json.loads((Path(__file__).parent / "cfg" / "config.json").read_text())
YEARS = CFG["years"]
VIX_TICKER = CFG.get("vix_ticker", "^VIX")
BASE, BOOST, HALF = 100, 200, 50
VIX_WIN = 60
TRADING_DAYS = 252
BOOST_SEQS = {("D", "U", "D"), ("D", "D", "D")}


def load(ticker):
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    spx = yf.download(ticker, start=start, end=end, progress=False,
                      auto_adjust=True)["Close"].squeeze()
    vix = yf.download(VIX_TICKER, start=start, end=end, progress=False,
                      auto_adjust=True)["Close"].squeeze()
    rets = spx.pct_change().dropna()
    up = (rets.values >= 0)
    states = np.where(up, "U", "D")
    vix_a = vix.reindex(rets.index).ffill()
    rm = vix_a.rolling(VIX_WIN, min_periods=20).mean()
    rs = vix_a.rolling(VIX_WIN, min_periods=20).std()
    z = ((vix_a - rm) / rs).values
    return rets.index, up, states, z


def split_masks(n):
    i1, i2 = int(n * 0.6), int(n * 0.8)
    pos = np.arange(n)
    return {"train": pos < i1, "val": (pos >= i1) & (pos < i2), "test": pos >= i2}


def boost_mask(states, order=3):
    n = len(states)
    m = np.zeros(n, dtype=bool)
    for t in range(order, n):
        if tuple(states[t - order:t]) in BOOST_SEQS:
            m[t] = True
    return m


def sizes_for(strategy, n, bmask, halve):
    s = np.full(n, BASE, dtype=float)
    if strategy == "BASE_FLAT":
        return s
    if strategy == "VIX_ZSCORE":
        s[halve] = HALF
        return s
    if strategy == "SIZE_UP":
        s[bmask] = BOOST
        return s
    if strategy == "COMBINED":
        s[bmask] = BOOST          # size up...
        s[halve] = HALF           # ...but VIX halve overrides (priority)
        return s
    raise ValueError(strategy)


def metr(sizes, up, mask):
    s, u = sizes[mask], up[mask]
    pnl = np.where(u, s, -s)
    n = int(mask.sum())
    wagered = float(s.sum())
    cum = float(pnl.sum())
    sh = pnl.mean() / pnl.std() * np.sqrt(TRADING_DAYS) if pnl.std() > 0 else 0
    eq = np.cumsum(pnl)
    dd = float((eq - np.maximum.accumulate(eq)).min()) if n else 0
    roi = cum / wagered * 100 if wagered else 0
    wr = u.mean() * 100 if n else 0
    return {"cum": cum, "wagered": wagered, "roi": roi, "sharpe": sh,
            "max_dd": dd, "wr": wr}


STRATS = ["BASE_FLAT", "VIX_ZSCORE", "SIZE_UP", "COMBINED"]


def analyze(name, ticker):
    idx, up, states, z = load(ticker)
    n = len(up)
    masks = split_masks(n)
    full = np.ones(n, dtype=bool)
    bmask = boost_mask(states)
    halve = np.nan_to_num(z, nan=-9) > 1.0  # NaN early -> not halved

    sizes = {st: sizes_for(st, n, bmask, halve) for st in STRATS}

    print(f"\n{'#'*96}\n# {name} ({ticker})  {idx[0].date()} -> {idx[-1].date()}  "
          f"{n} days  base P(Up)={up.mean()*100:.2f}%")
    print(f"# Halve days (VIX z>1): {int(halve.sum())} ({halve.mean()*100:.1f}%)  |  "
          f"Boost-seq days: {int(bmask.sum())} ({bmask.mean()*100:.1f}%)  |  "
          f"overlap (boost & halve): {int((bmask & halve).sum())}\n")

    # 1. Overall
    print("=== 1. OVERALL (full 10 years) ===")
    print(f"{'Metric':<18}" + "".join(f"{st:>14}" for st in STRATS))
    print("-" * (18 + 14 * len(STRATS)))
    M = {st: metr(sizes[st], up, full) for st in STRATS}
    print(f"{'Cumulative PnL':<18}" + "".join(f"{'$'+format(M[st]['cum'],'+,.0f'):>14}" for st in STRATS))
    print(f"{'Total wagered':<18}" + "".join(f"{'$'+format(M[st]['wagered'],',.0f'):>14}" for st in STRATS))
    print(f"{'ROI %':<18}" + "".join(f"{M[st]['roi']:>13.2f}%" for st in STRATS))
    print(f"{'Sharpe (daily)':<18}" + "".join(f"{M[st]['sharpe']:>14.2f}" for st in STRATS))
    print(f"{'Max drawdown':<18}" + "".join(f"{'$'+format(M[st]['max_dd'],'+,.0f'):>14}" for st in STRATS))
    print(f"{'Win rate (count)':<18}" + "".join(f"{M[st]['wr']:>13.2f}%" for st in STRATS))

    # 2. Train / Val / Test
    print("\n=== 2. TRAIN / VAL / TEST — cumulative PnL  (Sharpe in parens) ===")
    print(f"{'Phase':<7}" + "".join(f"{st:>20}" for st in STRATS))
    for ph in ("train", "val", "test"):
        cells = []
        for st in STRATS:
            m = metr(sizes[st], up, masks[ph])
            cells.append(f"{'$'+format(m['cum'],'+,.0f')+' ('+format(m['sharpe'],'.2f')+')':>20}")
        print(f"{ph:<7}" + "".join(cells))

    # 3. Yearly PnL
    print("\n=== 3. YEARLY PnL ===")
    print(f"{'Year':<6}" + "".join(f"{st:>13}" for st in STRATS))
    for y in sorted(set(idx.year)):
        ym = (idx.year == y)
        cells = []
        for st in STRATS:
            pnl = np.where(up[ym], sizes[st][ym], -sizes[st][ym]).sum()
            cells.append(f"{'$'+format(pnl,'+,.0f'):>13}")
        print(f"{y:<6}" + "".join(cells))

    # 4. COMBINED day-type composition
    print("\n=== 4. COMBINED day-type composition & win rates ===")
    halve_d = halve
    boost_d = bmask & ~halve          # boosted only when not halved
    normal_d = ~halve & ~bmask
    for lbl, m in [("Halved ($50)", halve_d), ("Boosted ($200)", boost_d),
                   ("Normal ($100)", normal_d)]:
        c = int(m.sum())
        wr = up[m].mean() * 100 if c else 0
        print(f"  {lbl:<16} {c:>5} days ({c/n*100:>4.1f}%)   win rate {wr:>5.1f}%")
    nb_lost = int((bmask & halve).sum())
    print(f"  (boost-sequence days suppressed by VIX halve: {nb_lost})")


def main():
    analyze("S&P 500", "^GSPC")
    analyze("Nasdaq", "^IXIC")


if __name__ == "__main__":
    main()
