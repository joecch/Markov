"""Yearly PnL comparison: BASE_FLAT vs VIX_ZSCORE (both LONG ONLY) on S&P 500, 10y."""

import numpy as np
import pandas as pd
import yfinance as yf
from rich import box
from rich.console import Console
from rich.table import Table

import iterations_oos as oos

console = Console(width=150)

end = pd.Timestamp.today().normalize()
start = (end - pd.DateOffset(years=10)).replace(month=1, day=1)
print(f"Window: {start.date()} -> {end.date()}  |  S&P 500  |  long-only, $100/day, 1:1 payout")

df = yf.download("^GSPC", start=start, end=end, progress=False, auto_adjust=True)
close = df["Close"].squeeze()
rets = close.pct_change().dropna()
states = pd.Series(np.where(rets >= 0, "Up", "Down"), index=rets.index)

vix_df = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=True)
vix_close = vix_df["Close"].squeeze()

pnl_base = oos.strat_base_flat(rets, states)
pnl_vixz = oos.strat_vix_zscore(rets, states, vix=vix_close, window=60)


def yearly(pnl):
    d = pd.DataFrame({"pnl": pnl})
    d["year"] = d.index.year
    g = d.groupby("year")["pnl"]
    out = pd.DataFrame({"pnl": g.sum()})
    out["cum"] = out["pnl"].cumsum()

    def sharpe(s):
        return s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0.0
    out["sharpe"] = g.apply(sharpe)
    return out


yb = yearly(pnl_base)
yv = yearly(pnl_vixz)

table = Table(
    title="S&P 500  —  Yearly P&L: BASE_FLAT vs VIX_ZSCORE  (both long-only)",
    box=box.SQUARE, header_style="bold cyan", title_style="bold",
)
table.add_column("Year", style="cyan")
table.add_column("BASE P&L", justify="right")
table.add_column("BASE Cum", justify="right")
table.add_column("BASE Sh", justify="right")
table.add_column("VIXZ P&L", justify="right")
table.add_column("VIXZ Cum", justify="right")
table.add_column("VIXZ Sh", justify="right")
table.add_column("P&L Δ", justify="right")


def money(v):
    s = f"${v:+,.0f}"
    return f"[red]{s}[/red]" if v < 0 else s


for y in yb.index:
    b, v = yb.loc[y], yv.loc[y]
    delta = v["pnl"] - b["pnl"]
    table.add_row(
        str(int(y)),
        money(b["pnl"]), f"${b['cum']:+,.0f}", f"{b['sharpe']:.2f}",
        money(v["pnl"]), f"${v['cum']:+,.0f}", f"{v['sharpe']:.2f}",
        money(delta),
    )

# Totals row
tb, tv = yb["pnl"].sum(), yv["pnl"].sum()
shb = pnl_base.mean() / pnl_base.std() * np.sqrt(252)
shv = pnl_vixz.mean() / pnl_vixz.std() * np.sqrt(252)
table.add_section()
table.add_row(
    "TOTAL", money(tb), f"${tb:+,.0f}", f"{shb:.2f}",
    money(tv), f"${tv:+,.0f}", f"{shv:.2f}", money(tv - tb),
    style="bold",
)

console.print(table)
