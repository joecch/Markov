"""Thorough PnL analysis of a Markov-sequence SIZING strategy.

Strategy (always LONG / bet Up every day):
  SIZE_UP = bet $200 on days where the prior 3-day sequence is D-U-D or D-D-D
            (historically P(Up) ~ 59-60%), else bet $100.
  BASE_FLAT = bet $100 every day.

Both bet Up every day, so they WIN on the same days — the count win-rate is
identical. The sizing only changes the DOLLAR weighting: it loads extra capital
onto days whose historical Up-rate is above the 54.9% base. The whole question
is whether those boosted days really win more, in-sample AND out-of-sample.

Angles covered:
  1. Overall metrics (PnL, ROI, Sharpe, Max DD, total wagered)
  2. Boosted vs normal day win-rate and the incremental PnL the boost adds
  3. Train / Val / Test split (60/20/20) — does the boost help out-of-sample?
  4. Yearly PnL (BASE vs SIZE_UP vs incremental)
  5. OOS-honest check: learn the >58% 3-day sequences on TRAIN, apply to TEST
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CFG = json.loads((Path(__file__).parent / "cfg" / "config.json").read_text())
YEARS = CFG["years"]
BASE = 100
BOOST = 200
TRADING_DAYS = 252
BOOST_SEQS = {("D", "U", "D"), ("D", "D", "D")}  # user-identified 3-day setups


def load(ticker):
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    close = yf.download(ticker, start=start, end=end, progress=False,
                        auto_adjust=True)["Close"].squeeze()
    rets = close.pct_change().dropna()
    up = (rets.values >= 0)
    states = np.where(up, "U", "D")
    return rets.index, up, states


def split_masks(n):
    i1, i2 = int(n * 0.6), int(n * 0.8)
    pos = np.arange(n)
    return {"train": pos < i1, "val": (pos >= i1) & (pos < i2), "test": pos >= i2}


def boost_mask_fixed(states, seqs=BOOST_SEQS, order=3):
    n = len(states)
    m = np.zeros(n, dtype=bool)
    for t in range(order, n):
        if tuple(states[t - order:t]) in seqs:
            m[t] = True
    return m


def learn_boost_seqs(states, up, train_mask, order=3, thr=0.58, min_n=30):
    cnt = defaultdict(lambda: [0, 0])
    for t in np.where(train_mask)[0]:
        if t < order:
            continue
        cnt[tuple(states[t - order:t])][0 if up[t] else 1] += 1
    return {s for s, (u, d) in cnt.items() if (u + d) >= min_n and u / (u + d) >= thr}


def bet_sizes(boost_mask):
    return np.where(boost_mask, BOOST, BASE).astype(float)


def pnl_series(sizes, up):
    return np.where(up, sizes, -sizes)


def block_metrics(sizes, up, mask):
    s = sizes[mask]
    u = up[mask]
    pnl = np.where(u, s, -s)
    n = int(mask.sum())
    wins = int(u.sum())
    wagered = float(s.sum())
    cum = float(pnl.sum())
    wr = wins / n * 100 if n else 0
    sh = pnl.mean() / pnl.std() * np.sqrt(TRADING_DAYS) if pnl.std() > 0 else 0
    eq = np.cumsum(pnl)
    dd = float((eq - np.maximum.accumulate(eq)).min()) if n else 0
    roi = cum / wagered * 100 if wagered else 0
    return {"n": n, "wins": wins, "wr": wr, "wagered": wagered,
            "cum": cum, "roi": roi, "sharpe": sh, "max_dd": dd}


def analyze(name, ticker):
    idx, up, states = load(ticker)
    n = len(up)
    masks = split_masks(n)
    full = np.ones(n, dtype=bool)
    base_rate = up.mean() * 100

    bmask = boost_mask_fixed(states)
    base_sizes = np.full(n, BASE, dtype=float)
    boost_sizes = bet_sizes(bmask)

    print(f"\n{'#'*84}\n# {name} ({ticker})   {idx[0].date()} -> {idx[-1].date()}   "
          f"{n} days   base P(Up)={base_rate:.2f}%")
    print(f"# SIZE_UP: $200 on prior-3 in {{D U D, D D D}} else $100; always Up\n")

    # ---- 1. Overall comparison ----
    b = block_metrics(base_sizes, up, full)
    s = block_metrics(boost_sizes, up, full)
    print("=== 1. OVERALL (full 10 years) ===")
    hdr = f"{'Metric':<22}{'BASE_FLAT':>16}{'SIZE_UP':>16}{'Diff':>14}"
    print(hdr)
    print("-" * len(hdr))
    def line(lbl, bv, sv, money=True, pct=False):
        if pct:
            print(f"{lbl:<22}{bv:>15.2f}%{sv:>15.2f}%{sv-bv:>+13.2f}")
        elif money:
            print(f"{lbl:<22}{'$'+format(bv,',.0f'):>16}{'$'+format(sv,',.0f'):>16}"
                  f"{'$'+format(sv-bv,'+,.0f'):>14}")
        else:
            print(f"{lbl:<22}{bv:>16.2f}{sv:>16.2f}{sv-bv:>+14.2f}")
    line("Total wagered", b["wagered"], s["wagered"])
    line("Cumulative PnL", b["cum"], s["cum"])
    line("ROI (PnL/wagered)", b["roi"], s["roi"], money=False, pct=True)
    line("Win rate (count)", b["wr"], s["wr"], money=False, pct=True)
    line("Sharpe (daily)", b["sharpe"], s["sharpe"], money=False)
    line("Max drawdown", b["max_dd"], s["max_dd"])

    # ---- 2. Boosted vs normal days ----
    print("\n=== 2. BOOSTED vs NORMAL days (the source of the edge) ===")
    nb = int(bmask.sum())
    bd_wr = up[bmask].mean() * 100 if nb else 0
    nd_wr = up[~bmask].mean() * 100
    incr = BASE * (int(up[bmask].sum()) - int((~up[bmask]).sum() & True) ) if False else \
           BASE * (2 * int(up[bmask].sum()) - nb)
    print(f"  Boosted days:            {nb}  ({nb/n*100:.1f}% of all days)")
    print(f"  Win rate on boosted days:{bd_wr:>7.2f}%   (vs {nd_wr:.2f}% on normal days, "
          f"{base_rate:.2f}% overall)")
    print(f"  Extra wagered on boosts: ${BASE*nb:,}")
    print(f"  Incremental PnL (the boost's net contribution): ${incr:+,}")
    print(f"  Edge per extra $ wagered: {(2*bd_wr/100-1)*100:+.1f}%")

    # ---- 3. Train / Val / Test ----
    print("\n=== 3. TRAIN / VAL / TEST (60/20/20) — does the boost hold OOS? ===")
    print(f"  {'Phase':<7}{'days':>6}{'boost':>7}{'boostWR':>9}{'BASE PnL':>11}"
          f"{'SIZE PnL':>11}{'Incr':>9}")
    for ph in ("train", "val", "test"):
        mk = masks[ph]
        bm = block_metrics(base_sizes, up, mk)
        sm = block_metrics(boost_sizes, up, mk)
        bcnt = int((bmask & mk).sum())
        bwr = up[bmask & mk].mean() * 100 if bcnt else 0
        print(f"  {ph:<7}{int(mk.sum()):>6}{bcnt:>7}{bwr:>8.1f}%"
              f"{'$'+format(bm['cum'],'+,.0f'):>11}{'$'+format(sm['cum'],'+,.0f'):>11}"
              f"{'$'+format(sm['cum']-bm['cum'],'+,.0f'):>9}")

    # ---- 4. Yearly ----
    print("\n=== 4. YEARLY PnL ===")
    yrs = pd.Series(idx.year, index=range(n))
    bpnl = pnl_series(base_sizes, up)
    spnl = pnl_series(boost_sizes, up)
    print(f"  {'Year':<6}{'boost':>7}{'boostWR':>9}{'BASE':>10}{'SIZE_UP':>10}{'Incr':>9}")
    for y in sorted(set(idx.year)):
        ym = (idx.year == y)
        bcnt = int((bmask & ym).sum())
        bwr = up[bmask & ym].mean() * 100 if bcnt else 0
        print(f"  {y:<6}{bcnt:>7}{bwr:>8.1f}%{'$'+format(bpnl[ym].sum(),'+,.0f'):>10}"
              f"{'$'+format(spnl[ym].sum(),'+,.0f'):>10}"
              f"{'$'+format(spnl[ym].sum()-bpnl[ym].sum(),'+,.0f'):>9}")

    # ---- 5. OOS-honest: learn on train, apply to test ----
    print("\n=== 5. OOS-HONEST: learn >58% 3-day seqs on TRAIN, apply to TEST ===")
    learned = learn_boost_seqs(states, up, masks["train"])
    print(f"  Learned boost sequences (train P(Up)>58%, n>=30): "
          f"{sorted(' '.join(s) for s in learned) if learned else '(none)'}")
    lmask = boost_mask_fixed(states, seqs=learned) if learned else np.zeros(n, bool)
    for ph in ("val", "test"):
        mk = masks[ph]
        cnt = int((lmask & mk).sum())
        wr = up[lmask & mk].mean() * 100 if cnt else 0
        incr_ph = BASE * (2 * int(up[lmask & mk].sum()) - cnt)
        print(f"  {ph:<5}: {cnt} boosted days, boostWR {wr:.1f}%, "
              f"incremental PnL ${incr_ph:+,}")


def main():
    analyze("S&P 500", "^GSPC")
    analyze("Nasdaq", "^IXIC")


if __name__ == "__main__":
    main()
