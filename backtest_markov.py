"""Binary-market backtest of the 1-day Markov signal with quality filters.

Reads constants from cfg/config.json.

Base signal: yesterday's close-to-close return < 0 (Down) -> bet on Up today.
Market: binary, 1:1 payout. No transaction costs.

Filters (each checked using only info known at end of yesterday — no look-ahead):
  - Uptrend:    close(t-1) > SMA(sma_window)(t-1)
  - Magnitude:  return(t-1) <= magnitude_threshold
  - Vol regime: VIX(t-1) < VIX SMA(vix_sma_window)(t-1)

Tested configurations:
  Baseline      no filters
  + Uptrend     uptrend only
  + Magnitude   magnitude only
  + Vol         vol regime only
  All filters   uptrend AND magnitude AND vol (intersection)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from rich import box
from rich.console import Console
from rich.table import Table

CFG = json.loads((Path(__file__).parent / "cfg" / "config.json").read_text())
TICKERS = CFG["tickers"]
VIX_TICKER = CFG["vix_ticker"]
YEARS = CFG["years"]
BASE_BET = CFG["base_bet"]
TRADING_DAYS = CFG["trading_days"]
MAG_THRESHOLD = CFG["filters"]["magnitude_threshold"]
SMA_WIN = CFG["filters"]["sma_window"]
VIX_SMA_WIN = CFG["filters"]["vix_sma_window"]

console = Console(width=140)


def make_signal(
    close: pd.Series,
    vix: pd.Series,
    use_uptrend: bool = False,
    use_magnitude: bool = False,
    use_vol: bool = False,
) -> tuple[np.ndarray, pd.Series, np.ndarray]:
    rets = close.pct_change().dropna()
    close_a = close.loc[rets.index]
    states = np.where(rets.values >= 0, "Up", "Down")

    sma200 = close_a.rolling(SMA_WIN).mean()
    vix_a = vix.reindex(rets.index).ffill()
    vix_sma = vix_a.rolling(VIX_SMA_WIN).mean()

    n = len(rets)
    signal = np.zeros(n, dtype=bool)
    for t in range(1, n):
        if states[t - 1] != "Down":
            continue
        if use_uptrend:
            s = sma200.iloc[t - 1]
            if pd.isna(s) or close_a.iloc[t - 1] <= s:
                continue
        if use_magnitude:
            if rets.iloc[t - 1] > MAG_THRESHOLD:
                continue
        if use_vol:
            v, vs = vix_a.iloc[t - 1], vix_sma.iloc[t - 1]
            if pd.isna(v) or pd.isna(vs) or v >= vs:
                continue
        signal[t] = True

    return signal, rets, states


def backtest(rets: pd.Series, states: np.ndarray, signal: np.ndarray) -> dict:
    daily_pnl = np.zeros(len(rets))
    trades: list[int] = []
    for t in range(1, len(rets)):
        if not signal[t]:
            continue
        if states[t] == "Up":
            daily_pnl[t] = BASE_BET
            trades.append(BASE_BET)
        else:
            daily_pnl[t] = -BASE_BET
            trades.append(-BASE_BET)
    return {
        "daily_pnl": pd.Series(daily_pnl, index=rets.index),
        "trades": trades,
    }


def metrics(result: dict) -> dict:
    daily_pnl = result["daily_pnl"]
    trades = result["trades"]
    cum = daily_pnl.cumsum()
    cum_pnl = float(cum.iloc[-1]) if len(cum) else 0.0

    mean_d = daily_pnl.mean()
    std_d = daily_pnl.std()
    sharpe = (
        float(mean_d / std_d * np.sqrt(TRADING_DAYS)) if std_d > 0 else 0.0
    )

    n_trades = len(trades)
    n_wins = sum(1 for x in trades if x > 0)
    n_losses = n_trades - n_wins
    win_rate = n_wins / n_trades * 100 if n_trades else 0.0
    avg_per_trade = sum(trades) / n_trades if n_trades else 0.0

    peak = cum.cummax()
    dd = cum - peak
    max_dd = float(dd.min()) if len(dd) else 0.0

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


def render(name: str, results: dict[str, dict]) -> None:
    table = Table(
        title=f"{name}  —  yesterday DOWN -> bet UP  |  ${BASE_BET} flat  |  1:1 payout",
        box=box.SQUARE,
        header_style="bold cyan",
        title_style="bold magenta",
    )
    table.add_column("Metric", style="cyan")
    for strat_name in results:
        table.add_column(strat_name, justify="right")

    rows = [
        ("# Trades", lambda m: f"{m['n_trades']}"),
        ("Wins / Losses", lambda m: f"{m['n_wins']} / {m['n_losses']}"),
        ("Win Rate", lambda m: f"{m['win_rate']:.2f}%"),
        ("Avg P&L / Trade", lambda m: f"${m['avg_per_trade']:+,.2f}"),
        ("Cumulative Return", lambda m: f"${m['cum_pnl']:+,.2f}"),
        ("Sharpe Ratio", lambda m: f"{m['sharpe']:.2f}"),
        ("Max Drawdown", lambda m: f"${m['max_dd']:+,.2f}"),
    ]
    for label, fn in rows:
        table.add_row(label, *[fn(results[s]) for s in results])
    console.print(table)
    console.print()


def main() -> None:
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=YEARS)

    console.print(
        f"[bold]Backtest window:[/bold] {start.date()} -> {end.date()}  "
        f"(~{YEARS} years)"
    )
    console.print(
        f"[bold]Base signal:[/bold] yesterday Down -> bet Up today  |  "
        f"${BASE_BET} flat  |  1:1 payout"
    )
    console.print(
        f"[dim]Filters — Uptrend: close > SMA{SMA_WIN};  "
        f"Magnitude: ret <= {MAG_THRESHOLD*100:.1f}%;  "
        f"Vol: VIX < VIX SMA{VIX_SMA_WIN}[/dim]"
    )
    console.print()

    vix_df = yf.download(
        VIX_TICKER, start=start, end=end, progress=False, auto_adjust=True
    )
    vix = vix_df["Close"].squeeze()

    configs = [
        ("Baseline", dict()),
        ("+ Uptrend", dict(use_uptrend=True)),
        ("+ Magnitude", dict(use_magnitude=True)),
        ("+ Vol", dict(use_vol=True)),
        ("All filters", dict(use_uptrend=True, use_magnitude=True, use_vol=True)),
    ]

    for name, ticker in TICKERS.items():
        df = yf.download(
            ticker, start=start, end=end, progress=False, auto_adjust=True
        )
        close = df["Close"].squeeze()

        results = {}
        for label, fconfig in configs:
            sig, rets, states = make_signal(close, vix, **fconfig)
            pnl_res = backtest(rets, states, sig)
            results[label] = metrics(pnl_res)
        render(name, results)


if __name__ == "__main__":
    main()
