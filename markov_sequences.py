"""Enumerate 1-to-5-day Up/Down sequences and report P(next day = Up).

Use case: you bet UP every day. This finds prior-day sequences after which the
NEXT day is Up with high probability (> 58%), so you can size up on those days.

For each order k in 1..5 and each binary sequence s of the prior k days
(oldest -> yesterday), compute:
  n        = number of times that sequence occurred
  P(Up)    = fraction of those occurrences whose NEXT day was Up
  freq     = n / total days (how often you'd get this setup)

Reliability note: P(Up) from a small n is noisy. Standard error ~ sqrt(p(1-p)/n);
for n=80, p=0.58 the 95% band is roughly +/-11 pts. Prefer higher n.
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
TARGET = 0.58
MIN_N = 30  # minimum occurrences to treat a sequence as informative


def load(ticker):
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    close = yf.download(ticker, start=start, end=end, progress=False,
                        auto_adjust=True)["Close"].squeeze()
    rets = close.pct_change().dropna()
    states = np.where(rets.values >= 0, "U", "D")
    return states, start, end


def sequence_table(states, k):
    """Return list of (seq_str, n, p_up) for every length-k prior sequence."""
    counts = defaultdict(lambda: [0, 0])  # seq -> [next_up, next_down]
    n = len(states)
    for t in range(k, n):
        seq = tuple(states[t - k:t])  # oldest -> yesterday
        counts[seq][0 if states[t] == "U" else 1] += 1
    rows = []
    for seq, (up, dn) in counts.items():
        tot = up + dn
        rows.append((" ".join(seq), tot, up / tot * 100))
    rows.sort(key=lambda r: -r[2])
    return rows


def se(p, n):
    p = p / 100
    return 100 * (p * (1 - p) / n) ** 0.5 if n else 0


def analyze(name, ticker):
    states, start, end = load(ticker)
    total = len(states)
    base = (states == "U").mean() * 100
    print(f"\n{'='*78}")
    print(f"{name} ({ticker})   window {start.date()} -> {end.date()}   "
          f"{total} days")
    print(f"Unconditional P(Up) = {base:.2f}%   |   target threshold = "
          f"{TARGET*100:.0f}%")
    print("Sequence shown oldest -> yesterday;  P(Up) = next-day Up rate\n")

    # Consolidated: all orders, sequences above target with enough support
    winners = []
    per_order = {}
    for k in range(1, 6):
        rows = sequence_table(states, k)
        per_order[k] = rows
        for seq, n, p in rows:
            if p > TARGET * 100 and n >= MIN_N:
                winners.append((k, seq, n, p, n / total * 100))
    winners.sort(key=lambda r: -r[3])

    print(f"--- Sequences with P(Up) > {TARGET*100:.0f}%  and  n >= {MIN_N} "
          f"(sorted by P(Up)) ---")
    if not winners:
        print("  (none)")
    else:
        print(f"  {'Order':<6}{'Sequence (t-k .. t-1)':<26}{'n':>5}"
              f"{'P(Up)':>9}{'95% band':>14}{'freq':>8}")
        for k, seq, n, p, freq in winners:
            half = 1.96 * se(p, n)
            band = f"{p-half:.1f}-{p+half:.1f}%"
            print(f"  {k:<6}{seq:<26}{n:>5}{p:>8.1f}%{band:>14}{freq:>7.1f}%")

    # Per-order full breakdown (top of each, with base-rate marker)
    for k in range(1, 6):
        print(f"\n--- {k}-day sequences (all {2**k}) ---")
        print(f"  {'Sequence':<26}{'n':>6}{'P(Up)':>9}  flag")
        for seq, n, p in per_order[k]:
            flag = ""
            if p > TARGET * 100:
                flag = ">58%" + (" *" if n >= MIN_N else " (low n)")
            elif p > base:
                flag = ">base"
            print(f"  {seq:<26}{n:>6}{p:>8.1f}%  {flag}")


def main():
    analyze("S&P 500", "^GSPC")
    analyze("Nasdaq", "^IXIC")


if __name__ == "__main__":
    main()
