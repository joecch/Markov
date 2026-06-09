"""Current VIX_ZSCORE regime read for S&P 500.

Shows the 60-day VIX z-score (the VIX_ZSCORE signal driver) and whether the
strategy is currently in FULL-bet or HALVE-bet mode, plus recent trajectory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from rich import box
from rich.console import Console
from rich.table import Table

console = Console(width=120)
WINDOW = 60

end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
start = end - pd.DateOffset(years=2)  # enough history for 60d rolling

spx = yf.download("^GSPC", start=start, end=end, progress=False, auto_adjust=True)["Close"].squeeze()
vix = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=True)["Close"].squeeze()

df = pd.DataFrame({"spx": spx, "vix": vix}).dropna()
df["spx_ret"] = df["spx"].pct_change()
df["vix_mean"] = df["vix"].rolling(WINDOW, min_periods=20).mean()
df["vix_std"] = df["vix"].rolling(WINDOW, min_periods=20).std()
df["z"] = (df["vix"] - df["vix_mean"]) / df["vix_std"]
df["signal"] = np.where(df["z"] > 1.0, "HALVE ($50)", "FULL ($100)")

cur = df.iloc[-1]
prev = df.iloc[-2]

# ---- Current state summary ----
console.print(f"\n[bold]As of {df.index[-1].date()}[/bold]  (60-day VIX z-score regime detector)\n")

state = Table(box=box.SQUARE, show_header=False)
state.add_column("metric", style="cyan")
state.add_column("value", justify="right")
state.add_row("Trading day", f"{df.index[-1].date()}")
state.add_row("", "")
state.add_row("S&P 500 close", f"{cur['spx']:,.2f}")
state.add_row("S&P 500 vs 200d SMA", f"{(cur['spx'] / df['spx'].rolling(200).mean().iloc[-1] - 1) * 100:+.1f}%")
state.add_row("", "")
state.add_row("VIX (current)", f"{cur['vix']:.2f}")
state.add_row(f"VIX {WINDOW}-day mean", f"{cur['vix_mean']:.2f}")
state.add_row(f"VIX {WINDOW}-day std", f"{cur['vix_std']:.2f}")
state.add_row("VIX z-score", f"{cur['z']:+.2f}")
state.add_row("Threshold to halve", "> +1.00")
state.add_row("", "")
_halve = cur["z"] > 1.0
state.add_row(
    "Halve bet?",
    "[bold red]YES — HALVE ($50)[/bold red]" if _halve
    else "[bold green]NO — FULL BET ($100)[/bold green]",
)
console.print(state)

zc = cur["z"]
if zc > 1.0:
    verdict = f"[bold red]HALVE[/bold red] — z-score {zc:+.2f} is ABOVE +1. Bet $50 (volatility unusually elevated)."
else:
    headroom = cur["vix_mean"] + 1.0 * cur["vix_std"]
    verdict = (f"[bold green]FULL BET[/bold green] — z-score {zc:+.2f} is BELOW +1. Bet $100. "
               f"VIX would need to exceed ~{headroom:.1f} to trigger a halve.")
console.print(f"\n[bold]Current signal:[/bold] {verdict}\n")

# ---- Recent trajectory ----
tbl = Table(title=f"Last 20 trading days  (halve when z > +1.00)", box=box.SQUARE,
            header_style="bold cyan", title_style="bold")
tbl.add_column("Date", style="cyan")
tbl.add_column("SPX Close", justify="right")
tbl.add_column("SPX %", justify="right")
tbl.add_column("VIX", justify="right")
tbl.add_column(f"VIX {WINDOW}d mean", justify="right")
tbl.add_column("z-score", justify="right")
tbl.add_column("Signal", justify="right")

for d, r in df.tail(20).iterrows():
    ret = r["spx_ret"]
    ret_s = f"{ret*100:+.2f}%"
    ret_s = f"[red]{ret_s}[/red]" if ret < 0 else f"[green]{ret_s}[/green]"
    z = r["z"]
    sig = r["signal"]
    sig_s = f"[red]{sig}[/red]" if "HALVE" in sig else sig
    z_s = f"[red]{z:+.2f}[/red]" if z > 1.0 else f"{z:+.2f}"
    tbl.add_row(str(d.date()), f"{r['spx']:,.2f}", ret_s, f"{r['vix']:.2f}",
                f"{r['vix_mean']:.2f}", z_s, sig_s)

console.print(tbl)

# ---- How often the signal fires ----
share = (df["z"] > 1.0).mean()
console.print(f"\n[dim]Over the last 2 years, the halve signal was active on "
              f"{share*100:.1f}% of days.[/dim]")


# ---- HTML report (email-friendly, banded tables) ----
def build_html() -> str:
    latest_date = df.index[-1].date()
    pct200 = (cur["spx"] / df["spx"].rolling(200).mean().iloc[-1] - 1) * 100
    halve = cur["z"] > 1.0
    headroom = cur["vix_mean"] + cur["vix_std"]

    action_txt = "YES — HALVE ($50)" if halve else "NO — FULL BET ($100)"
    action_color = "#c0392b" if halve else "#1e8449"
    headline = ("HALVE ($50) — reduce the bet" if halve
                else "FULL BET ($100) — not halving")

    font = ("-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,"
            "Arial,sans-serif")
    head_bg, band_bg, white = "#ececec", "#f4f4f4", "#ffffff"

    if pct200 >= 0:
        sma_txt = f"(+{pct200:.1f}% above 200-day SMA)"
    else:
        sma_txt = f"({abs(pct200):.1f}% below 200-day SMA)"

    snap = [
        ("Trading day", str(latest_date), None),
        ("S&P 500 close", f"{cur['spx']:,.2f} {sma_txt}", None),
        ("VIX now", f"{cur['vix']:.2f}", None),
        (f"VIX {WINDOW}-day mean", f"{cur['vix_mean']:.2f}", None),
        (f"VIX {WINDOW}-day std", f"{cur['vix_std']:.2f}", None),
        ("VIX z-score", f"{cur['z']:+.2f}", None),
        ("Halve threshold", "&gt; +1.00", None),
        ("Halve bet?", action_txt, action_color),
    ]
    snap_rows = []
    for i, (k, v, color) in enumerate(snap):
        bg = band_bg if i % 2 == 0 else white
        vstyle = "padding:10px 16px;" + (
            f"color:{color};font-weight:700;" if color else "color:#1a1a1a;")
        snap_rows.append(
            f'<tr style="background:{bg};">'
            f'<td style="padding:10px 16px;color:#555;">{k}</td>'
            f'<td style="{vstyle}">{v}</td></tr>')

    hist_hdr = ["Date", "S&P 500 Close", "S&P 500 %", "VIX",
                f"VIX {WINDOW}d mean", "z-score", "Signal"]
    hist_head = "".join(
        f'<th style="text-align:{"left" if j == 0 else "right"};'
        f'background:{head_bg};padding:9px 14px;font-size:13px;">{h}</th>'
        for j, h in enumerate(hist_hdr))

    hist_rows = []
    for i, (d, r) in enumerate(df.tail(20).iterrows()):
        bg = band_bg if i % 2 == 0 else white
        ret = r["spx_ret"] * 100
        retc = "#c0392b" if ret < 0 else "#1e8449"
        z = r["z"]
        zc = "#c0392b" if z > 1.0 else "#1a1a1a"
        sig = r["signal"]
        sigc = "#c0392b" if "HALVE" in sig else "#1e8449"
        cells = [
            (str(d.date()), "left", "#1a1a1a", False),
            (f"{r['spx']:,.2f}", "right", "#1a1a1a", False),
            (f"{ret:+.2f}%", "right", retc, False),
            (f"{r['vix']:.2f}", "right", "#1a1a1a", False),
            (f"{r['vix_mean']:.2f}", "right", "#1a1a1a", False),
            (f"{z:+.2f}", "right", zc, False),
            (sig, "right", sigc, True),
        ]
        tds = "".join(
            f'<td style="padding:8px 14px;text-align:{a};color:{c};'
            f'font-size:13px;{"font-weight:700;" if b else ""}">{val}</td>'
            for val, a, c, b in cells)
        hist_rows.append(f'<tr style="background:{bg};">{tds}</tr>')

    return f"""<div style="font-family:{font};color:#1a1a1a;font-size:14px;">
<p style="font-size:16px;margin:0 0 14px;">Current read:
  <b style="color:{action_color};">{headline}</b></p>
<table style="border-collapse:collapse;width:100%;max-width:680px;">
<tr><th style="text-align:left;background:{head_bg};padding:11px 16px;">Metric</th>
<th style="text-align:left;background:{head_bg};padding:11px 16px;">Value</th></tr>
{chr(10).join(snap_rows)}
</table>
<p style="font-size:13px;color:#777;margin:18px 0 8px;">
VIX would need to exceed ~{headroom:.1f} to flip to HALVE. &nbsp; Last 20 trading days:</p>
<table style="border-collapse:collapse;width:100%;max-width:680px;">
<tr>{hist_head}</tr>
{chr(10).join(hist_rows)}
</table>
<p style="font-size:12px;color:#999;margin-top:14px;">
Signal rule: halve the bet when the VIX 60-day z-score exceeds +1.0.
Source: Yahoo Finance.</p>
</div>"""


reports = Path(__file__).parent / "reports"
reports.mkdir(exist_ok=True)
html_path = reports / f"vix_regime_{df.index[-1].date()}.html"
html_path.write_text(build_html(), encoding="utf-8")
console.print(f"\n[bold green]HTML report saved:[/bold green] {html_path}")
