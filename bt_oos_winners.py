"""One-off backtest: COMPOSITE_Z and VIX_ZSCORE on S&P 500, full 10-year window.

Output goes to stdout only — does not touch the workbook.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from rich import box
from rich.console import Console
from rich.table import Table

import iterations_oos as oos

console = Console(width=140)

# 10-year window with first year fully covered
end = pd.Timestamp.today().normalize()
start = (end - pd.DateOffset(years=10)).replace(month=1, day=1)
print(f"Window: {start.date()} -> {end.date()}")

# Market data
df = yf.download("^GSPC", start=start, end=end, progress=False, auto_adjust=True)
close = df["Close"].squeeze()
rets = close.pct_change().dropna()
states = pd.Series(np.where(rets >= 0, "Up", "Down"), index=rets.index)

# Aux data needed by COMPOSITE_Z and VIX_ZSCORE
aux_close = {}
aux_rets = {}
for label, ticker in [("VIX", "^VIX"), ("TLT", "TLT"), ("GLD", "GLD"),
                      ("HYG", "HYG"), ("UUP", "UUP")]:
    aux_df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    c = aux_df["Close"].squeeze()
    aux_close[label] = c
    aux_rets[label] = c.pct_change().dropna()

# Full-period mask (we want the whole 10y window)
full_mask = pd.Series(True, index=rets.index)

# Run all three strategies
results = {}

# Baseline: flat $100 every day, no cap
results["BASE_FLAT"] = oos.compute_phase_metrics(
    oos.strat_base_flat(rets, states), full_mask
)

# VIX_ZSCORE
results["VIX_ZSCORE"] = oos.compute_phase_metrics(
    oos.strat_vix_zscore(rets, states, vix=aux_close["VIX"], window=60), full_mask
)

# COMPOSITE_Z
results["COMPOSITE_Z"] = oos.compute_phase_metrics(
    oos.strat_composite_zscore(
        rets, states,
        vix=aux_close["VIX"],
        tlt_rets=aux_rets["TLT"],
        gld_rets=aux_rets["GLD"],
        hyg_rets=aux_rets["HYG"],
        uup_rets=aux_rets["UUP"],
    ),
    full_mask,
)

# Render
table = Table(
    title=(
        "S&P 500  —  Full 10-year backtest  |  max bet $100, no cap escalation, 1:1 payout"
    ),
    box=box.SQUARE,
    header_style="bold cyan",
    title_style="bold",
)
table.add_column("Strategy", style="cyan")
table.add_column("# Trades", justify="right")
table.add_column("Win Rate", justify="right")
table.add_column("Avg P&L / Trade", justify="right")
table.add_column("Cumulative Return", justify="right")
table.add_column("Max Drawdown", justify="right")
table.add_column("Sharpe Ratio", justify="right")

for name, m in results.items():
    table.add_row(
        name,
        f"{m['n_trades']:,}",
        f"{m['win_rate']:.2f}%",
        f"${m['avg_per_trade']:+,.2f}",
        f"${m['cum_pnl']:+,.2f}",
        f"${m['max_dd']:+,.2f}",
        f"{m['sharpe']:.2f}",
    )

console.print(table)
