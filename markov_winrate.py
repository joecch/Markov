"""Markov directional strategy search — maximize win rate (= cumulative return).

Goal: beat BASE_FLAT (bet Up every day) on directional accuracy using a
Markov chain, betting Up or Down $100 each day.

Why this is hard: with $100 flat bets, cum return = $100*(2*wins - N), so win
rate and cum return are the same objective. BASE_FLAT wins at the Up base rate
(~54.9%). Every 1-day and 2-day Markov state still favors Up (P(Up) > 50%), so
naive low-order Markov betting collapses to "always Up". Edge can only come from
higher-order or magnitude-enriched states where P(Down|state) > 50% AND that
holds out-of-sample.

Method: fit Markov transition counts on TRAIN only, choose config on VALIDATION,
report on TEST. 60/20/20 split. Default action is Up (capture drift); flip to
Down only on states whose TRAIN P(Down) clears a threshold with enough support.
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
BET = 100
TRADING_DAYS = 252


# ============ Data + split ============

def load(ticker):
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    close = yf.download(ticker, start=start, end=end, progress=False,
                        auto_adjust=True)["Close"].squeeze()
    rets = close.pct_change().dropna()
    up = (rets.values >= 0)
    return rets, up


def split_masks(n):
    i1, i2 = int(n * 0.6), int(n * 0.8)
    pos = np.arange(n)
    return {"train": pos < i1, "val": (pos >= i1) & (pos < i2), "test": pos >= i2}


# ============ Symbol encoders ============

def sym_direction(rets, up):
    """Symbol per day = 'U' or 'D'."""
    return np.where(up, "U", "D")


def sym_quartile(rets, up, train_mask):
    """Symbol per day = return quartile label '0'..'3' (cuts from TRAIN only)."""
    r = rets.values
    qs = np.quantile(r[train_mask], [0.25, 0.5, 0.75])
    labels = np.digitize(r, qs)  # 0..3
    return labels.astype(str)


# ============ Markov directional predictor ============

def markov_pred(symbols, up, train_mask, order, down_thr=0.50, min_count=20):
    """Predict Up/Down per day. Default Up; flip to Down when TRAIN P(Down|state)
    >= down_thr with >= min_count support. State = last `order` symbols (lagged)."""
    n = len(symbols)
    cnt = defaultdict(lambda: [0, 0])  # key -> [n_up, n_down]
    for t in np.where(train_mask)[0]:
        if t < order:
            continue
        key = tuple(symbols[t - order:t])
        cnt[key][0 if up[t] else 1] += 1

    pred_up = np.ones(n, dtype=bool)  # default: bet Up
    for t in range(order, n):
        key = tuple(symbols[t - order:t])
        u, d = cnt.get(key, (0, 0))
        tot = u + d
        if tot >= min_count and d / tot >= down_thr:
            pred_up[t] = False  # bet Down
    return pred_up


def streak_pred(up, n_streak):
    """Mean-reversion: bet Down after n_streak consecutive Up days, else Up."""
    n = len(up)
    pred_up = np.ones(n, dtype=bool)
    run = 0
    for t in range(n):
        # decide for day t using runs ending at t-1
        if run >= n_streak:
            pred_up[t] = False
        # update run with actual day t
        run = run + 1 if up[t] else 0
    return pred_up


# ============ Metrics ============

def metrics(pred_up, up, mask, rets_index):
    sel = mask
    correct = (pred_up == up)[sel]
    n = int(sel.sum())
    wins = int(correct.sum())
    losses = n - wins
    wr = wins / n * 100 if n else 0
    cum = BET * (wins - losses)
    n_down_bets = int((~pred_up[sel]).sum())
    # sharpe on daily pnl
    pnl = np.where(correct, BET, -BET).astype(float)
    sh = pnl.mean() / pnl.std() * np.sqrt(TRADING_DAYS) if pnl.std() > 0 else 0
    # max drawdown
    eq = np.cumsum(pnl)
    dd = float((eq - np.maximum.accumulate(eq)).min()) if n else 0
    return {"n": n, "wins": wins, "wr": wr, "cum": cum,
            "down_bets": n_down_bets, "sharpe": sh, "max_dd": dd}


# ============ Run ============

def run_market(name, ticker):
    rets, up = load(ticker)
    n = len(up)
    masks = split_masks(n)
    sd = sym_direction(rets, up)
    sq = sym_quartile(rets, up, masks["train"])

    configs = []
    configs.append(("BASE_FLAT", np.ones(n, dtype=bool)))
    # Pure directional higher-order, argmax (down_thr=0.5)
    for k in (1, 2, 3, 4, 5):
        configs.append((f"MK{k}_dir", markov_pred(sd, up, masks["train"], k, 0.50, 20)))
    # Directional with stricter Down thresholds
    for k in (3, 4, 5):
        for thr in (0.55, 0.58, 0.60):
            configs.append((f"MK{k}_t{int(thr*100)}",
                            markov_pred(sd, up, masks["train"], k, thr, 15)))
    # Quartile-enriched
    for k in (2, 3):
        configs.append((f"Q{k}_dir", markov_pred(sq, up, masks["train"], k, 0.50, 20)))
        for thr in (0.55, 0.60):
            configs.append((f"Q{k}_t{int(thr*100)}",
                            markov_pred(sq, up, masks["train"], k, thr, 15)))
    # Mean-reversion streaks
    for ns in (3, 4, 5):
        configs.append((f"STREAK{ns}", streak_pred(up, ns)))

    rows = []
    for cname, pred in configs:
        rows.append((cname,
                     metrics(pred, up, masks["train"], rets.index),
                     metrics(pred, up, masks["val"], rets.index),
                     metrics(pred, up, masks["test"], rets.index)))
    return name, rows, masks, rets


def fmt_row(cname, tr, va, te, base_te_wr):
    delta = te["wr"] - base_te_wr
    return (f"{cname:<12} "
            f"tr={tr['wr']:5.2f}% val={va['wr']:5.2f}% "
            f"TEST={te['wr']:5.2f}% (Δ{delta:+.2f}) "
            f"cum=${te['cum']:>+7,} down_bets={te['down_bets']:>4} "
            f"sh={te['sharpe']:.2f}")


def main():
    for name, ticker in (("S&P 500", "^GSPC"), ("Nasdaq", "^IXIC")):
        mk_name, rows, masks, rets = run_market(name, ticker)
        base = next(r for r in rows if r[0] == "BASE_FLAT")
        base_tr, base_va, base_te = base[1], base[2], base[3]
        print(f"\n{'='*92}\n{mk_name} ({ticker})  |  "
              f"train {int(masks['train'].sum())}d / val {int(masks['val'].sum())}d "
              f"/ test {int(masks['test'].sum())}d")
        print(f"BASE_FLAT: train WR {base_tr['wr']:.2f}%  val {base_va['wr']:.2f}%  "
              f"TEST {base_te['wr']:.2f}%  cum ${base_te['cum']:+,}\n")
        # sort non-base by validation WR desc
        others = [r for r in rows if r[0] != "BASE_FLAT"]
        others.sort(key=lambda r: -r[2]["wr"])
        print(f"{'Strategy':<12} {'metrics (train / val / TEST win-rate, Δ vs BASE test)':<60}")
        print("-" * 92)
        for cname, tr, va, te in others:
            print(fmt_row(cname, tr, va, te, base_te["wr"]))

        # Pick best by validation WR; report honest test outcome
        best = others[0]
        bn, btr, bva, bte = best
        print(f"\n>> Best on VALIDATION: {bn}  (val {bva['wr']:.2f}%)")
        print(f"   TEST: {bn} WR {bte['wr']:.2f}% vs BASE {base_te['wr']:.2f}%  "
              f"(Δ {bte['wr']-base_te['wr']:+.2f} pts)  "
              f"cum ${bte['cum']:+,} vs ${base_te['cum']:+,}")


if __name__ == "__main__":
    main()
