"""Yearly P&L breakdown for VIX_ZSCORE on S&P 500, 10-year window."""

import numpy as np
import pandas as pd
import yfinance as yf
from rich import box
from rich.console import Console
from rich.table import Table

import iterations_oos as oos

console = Console(width=140)

end = pd.Timestamp.today().normalize()
start = (end - pd.DateOffset(years=10)).replace(month=1, day=1)
print(f"Window: {start.date()} -> {end.date()}")

# SPX
df = yf.download("^GSPC", start=start, end=end, progress=False, auto_adjust=True)
close = df["Close"].squeeze()
rets = close.pct_change().dropna()
states = pd.Series(np.where(rets >= 0, "Up", "Down"), index=rets.index)

# VIX
vix_df = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=True)
vix_close = vix_df["Close"].squeeze()

# Run VIX_ZSCORE
daily_pnl = oos.strat_vix_zscore(rets, states, vix=vix_close, window=60)
daily_pnl.name = "pnl"

# Aggregate by year
df_yr = pd.DataFrame({"pnl": daily_pnl})
df_yr["year"] = df_yr.index.year
df_yr["is_win"] = df_yr["pnl"] > 0
df_yr["is_loss"] = df_yr["pnl"] < 0

yearly = df_yr.groupby("year").agg(
    days=("pnl", "size"),
    wins=("is_win", "sum"),
    losses=("is_loss", "sum"),
    yearly_pnl=("pnl", "sum"),
)
yearly["win_rate"] = yearly["wins"] / (yearly["wins"] + yearly["losses"]) * 100
yearly["cumulative"] = yearly["yearly_pnl"].cumsum()

# Sharpe per year (annualized using sqrt(252))
def year_sharpe(group):
    m = group["pnl"].mean()
    s = group["pnl"].std()
    return (m / s * np.sqrt(252)) if s > 0 else 0.0

yearly["sharpe"] = df_yr.groupby("year").apply(year_sharpe)

# Render
table = Table(
    title="S&P 500  —  VIX_ZSCORE  |  Yearly P&L breakdown  ($100 max bet, no cap)",
    box=box.SQUARE,
    header_style="bold cyan",
    title_style="bold",
)
table.add_column("Year", style="cyan")
table.add_column("Trading Days", justify="right")
table.add_column("Wins / Losses", justify="right")
table.add_column("Win Rate", justify="right")
table.add_column("Yearly P&L", justify="right")
table.add_column("Cumulative P&L", justify="right")
table.add_column("Sharpe", justify="right")

for y in yearly.index:
    r = yearly.loc[y]
    pnl_val = r["yearly_pnl"]
    pnl_str = f"${pnl_val:+,.2f}"
    if pnl_val < 0:
        pnl_str = f"[red]{pnl_str}[/red]"
    table.add_row(
        str(int(y)),
        f"{int(r['days'])}",
        f"{int(r['wins'])} / {int(r['losses'])}",
        f"{r['win_rate']:.2f}%",
        pnl_str,
        f"${r['cumulative']:+,.2f}",
        f"{r['sharpe']:.2f}",
    )

console.print(table)
