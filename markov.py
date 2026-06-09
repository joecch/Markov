"""Markov transition matrices + baseline binary-market backtest for S&P 500 and Nasdaq.

Reads constants from cfg/config.json.

States: Up (close-to-close return >= 0), Down (otherwise).
Matrices:
  - 1-day:  P(s_t+1 | s_t)            -- 2x2
  - 2-day:  P(s_t+1 | s_t-1, s_t)     -- 4x2, second-order Markov

Backtest:
  Rule: when yesterday was Down, place a $BASE_BET bet that today will be Up.
  Market: binary, 1:1 payout. Win +$BASE_BET, lose -$BASE_BET, no trade otherwise.
  No transaction costs / spread.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from rich import box
from rich.console import Console, Group
from rich.table import Table

CFG = json.loads((Path(__file__).parent / "cfg" / "config.json").read_text())
TICKERS = CFG["tickers"]
YEARS = CFG["years"]
BASE_BET = CFG["base_bet"]
CAP_BET = CFG["cap_bet"]
TRADING_DAYS = CFG["trading_days"]
VIX_TICKER = CFG.get("vix_ticker", "^VIX")
STATES = ["Up", "Down"]

# Strategy used for the PnL and PnL-by-Period detail sheets.
PNL_STRATEGY = "VIX_ZSCORE"
# Base strategy shown alongside PNL_STRATEGY in the PnL-by-Period sheet.
PNL_BASE_STRATEGY = "Every Day"
# Strategies shown in the Markov Analysis backtest comparison table.
ANALYSIS_STRATEGIES = ["After Down", "Every Day", f"Every Day cap ${CAP_BET}"]
# Sheets managed (overwritten) by this script; all others are preserved.
MANAGED_SHEETS = ["Markov Analysis", "PnL", "PnL by Period"]

console = Console(width=360)


def label(returns: pd.Series) -> np.ndarray:
    return np.where(returns >= 0, "Up", "Down")


def first_order(states: np.ndarray) -> pd.DataFrame:
    counts = pd.crosstab(
        pd.Series(states[:-1], name="from"),
        pd.Series(states[1:], name="to"),
    ).reindex(index=STATES, columns=STATES, fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0)


def second_order(states: np.ndarray) -> pd.DataFrame:
    pairs = [f"{a},{b}" for a, b in zip(states[:-2], states[1:-1])]
    nxt = states[2:]
    counts = pd.crosstab(
        pd.Series(pairs, name="from"),
        pd.Series(nxt, name="to"),
    ).reindex(
        index=[f"{a},{b}" for a in STATES for b in STATES],
        columns=STATES,
        fill_value=0,
    )
    return counts.div(counts.sum(axis=1), axis=0)


def make_matrix_table(df: pd.DataFrame, title: str, index_label: str) -> Table:
    table = Table(
        title=title,
        box=box.SQUARE,
        header_style="bold cyan",
        title_style="bold",
    )
    table.add_column(index_label, style="cyan")
    for col in df.columns:
        table.add_column(col, justify="right")
    for idx, row in df.iterrows():
        table.add_row(str(idx), *[f"{v * 100:.2f}%" for v in row])
    return table


def _compute_metrics(daily_pnl: pd.Series, trades: list[int]) -> dict:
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
        "daily_pnl": daily_pnl,
    }


def _bet_up(t: int, states: np.ndarray) -> tuple[float, int]:
    if states[t] == "Up":
        return BASE_BET, BASE_BET
    return -BASE_BET, -BASE_BET


def backtest_after_down(rets: pd.Series, states: np.ndarray) -> dict:
    """Bet UP only when yesterday was Down."""
    daily_pnl = np.zeros(len(rets))
    trades: list[int] = []
    for t in range(1, len(rets)):
        if states[t - 1] != "Down":
            continue
        pnl, trade = _bet_up(t, states)
        daily_pnl[t] = pnl
        trades.append(trade)
    return _compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def backtest_every_day(rets: pd.Series, states: np.ndarray) -> dict:
    """Bet UP every trading day regardless."""
    daily_pnl = np.zeros(len(rets))
    trades: list[int] = []
    for t in range(len(rets)):
        pnl, trade = _bet_up(t, states)
        daily_pnl[t] = pnl
        trades.append(trade)
    return _compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def backtest_every_day_cap(rets: pd.Series, states: np.ndarray) -> dict:
    """Bet UP every day. Default $BASE_BET. If past 2 days were both Down,
    escalate to $CAP_BET (cap). Stay at cap until a win, then reset."""
    daily_pnl = np.zeros(len(rets))
    trades: list[int] = []
    current_bet = BASE_BET
    for t in range(len(rets)):
        # Escalate to cap if at base and past 2 days were both Down
        if (
            current_bet == BASE_BET
            and t >= 2
            and states[t - 1] == "Down"
            and states[t - 2] == "Down"
        ):
            current_bet = CAP_BET

        if states[t] == "Up":
            daily_pnl[t] = current_bet
            trades.append(current_bet)
            current_bet = BASE_BET  # reset after win
        else:
            daily_pnl[t] = -current_bet
            trades.append(-current_bet)
    return _compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def backtest_every_day_cap_v2(rets: pd.Series, states: np.ndarray) -> dict:
    """Bet UP every day. Default $BASE_BET. After any LOSING bet, escalate
    to $CAP_BET (cap). Stay at cap until a win, then reset to base."""
    daily_pnl = np.zeros(len(rets))
    trades: list[int] = []
    current_bet = BASE_BET
    for t in range(len(rets)):
        if states[t] == "Up":
            daily_pnl[t] = current_bet
            trades.append(current_bet)
            current_bet = BASE_BET  # reset after win
        else:
            daily_pnl[t] = -current_bet
            trades.append(-current_bet)
            current_bet = CAP_BET  # escalate after loss (cap)
    return _compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def backtest_vix_zscore(rets: pd.Series, states: np.ndarray, vix: pd.Series,
                        window: int = 60) -> dict:
    """Long-only: bet UP $BASE_BET every day, but halve the bet when the VIX
    60-day rolling z-score exceeds +1 (unusually elevated volatility regime).
    No cap escalation."""
    vix_a = vix.reindex(rets.index).ffill()
    rm = vix_a.rolling(window, min_periods=20).mean()
    rs = vix_a.rolling(window, min_periods=20).std()
    z = (vix_a - rm) / rs

    daily_pnl = np.zeros(len(rets))
    trades: list[float] = []
    for t in range(len(rets)):
        zt = z.iloc[t]
        size = BASE_BET * (0.5 if (pd.notna(zt) and zt > 1.0) else 1.0)
        pnl = size if states[t] == "Up" else -size
        daily_pnl[t] = pnl
        trades.append(pnl)
    return _compute_metrics(pd.Series(daily_pnl, index=rets.index), trades)


def make_backtest_table(results: dict[str, dict]) -> Table:
    table = Table(
        title=f"Backtest  —  ${BASE_BET}/bet  |  1:1 payout",
        box=box.SQUARE,
        header_style="bold cyan",
        title_style="bold",
    )
    table.add_column("Metric", style="cyan")
    for strat in results:
        table.add_column(strat, justify="right")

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
    return table


def compute_block(name: str, ticker: str, start, end, vix: pd.Series) -> dict:
    df = yf.download(
        ticker, start=start, end=end, progress=False, auto_adjust=True
    )
    close = df["Close"].squeeze()
    rets = close.pct_change().dropna()
    states = label(rets)
    return {
        "name": name,
        "ticker": ticker,
        "n_obs": len(states),
        "n_up": int((states == "Up").sum()),
        "n_dn": int((states == "Down").sum()),
        "matrix_1d": first_order(states),
        "matrix_2d": second_order(states),
        "backtests": {
            "After Down": backtest_after_down(rets, states),
            "Every Day": backtest_every_day(rets, states),
            f"Every Day cap ${CAP_BET}": backtest_every_day_cap_v2(rets, states),
            "VIX_ZSCORE": backtest_vix_zscore(rets, states, vix),
        },
    }


def render_block(data: dict) -> Group:
    header = (
        f"[bold magenta]=== {data['name']} ({data['ticker']}) ===[/bold magenta]"
    )
    obs = (
        f"observations: {data['n_obs']}  | Up: {data['n_up']}  "
        f"Down: {data['n_dn']}  "
        f"| base rate Up: {data['n_up'] / data['n_obs']:.2%}"
    )
    return Group(
        header,
        obs,
        "",
        make_matrix_table(
            data["matrix_1d"],
            "1-day transition  P(s_t+1 | s_t)",
            "from (t)",
        ),
        "",
        make_matrix_table(
            data["matrix_2d"],
            "2-day transition  P(s_t+1 | s_t-1, s_t)",
            "from (t-1, t)",
        ),
        "",
        make_backtest_table(
            {k: data["backtests"][k] for k in ANALYSIS_STRATEGIES}
        ),
    )


# --- Institutional styling palette ---
NAVY = "1F3864"
LIGHT_BLUE = "D9E2F3"
LIGHTER_BLUE = "EEF1F8"
GREY = "595959"
LIGHT_GREY = "F2F2F2"

FONT_TITLE = Font(name="Calibri", size=18, bold=True, color=NAVY)
FONT_SUBTITLE = Font(name="Calibri", size=12, italic=True, color=GREY)
FONT_META = Font(name="Calibri", size=10, italic=True, color=GREY)
FONT_MARKET_HEADER = Font(name="Calibri", size=12, bold=True, color="FFFFFF")
FONT_OBS = Font(name="Calibri", size=9, italic=True, color=GREY)
FONT_TABLE_TITLE = Font(name="Calibri", size=11, bold=True, color=NAVY)
FONT_COL_HEADER = Font(name="Calibri", size=10, bold=True, color=NAVY)
FONT_LABEL = Font(name="Calibri", size=10, bold=True, color=NAVY)
FONT_DATA = Font(name="Calibri", size=10, color="000000")
FONT_FOOTER = Font(name="Calibri", size=9, italic=True, color=GREY)

# Loss-row highlight (yearly cumulative decreased vs prior year)
RED = "C00000"
FONT_LABEL_RED = Font(name="Calibri", size=10, bold=True, color=RED)
FONT_DATA_RED = Font(name="Calibri", size=10, bold=True, color=RED)

FILL_NAVY = PatternFill("solid", fgColor=NAVY)
FILL_LIGHT_BLUE = PatternFill("solid", fgColor=LIGHT_BLUE)
FILL_LIGHTER_BLUE = PatternFill("solid", fgColor=LIGHTER_BLUE)
FILL_BAND = PatternFill("solid", fgColor=LIGHT_GREY)

_thin = Side(style="thin", color="BFBFBF")
BORDER_CELL = Border(left=_thin, right=_thin, top=_thin, bottom=_thin)

ALIGN_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=False)
ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")

FMT_DOLLAR = '$#,##0.00;[Red]($#,##0.00)'
FMT_PCT = "0.00%"
FMT_INT = "#,##0"
FMT_RATIO = "0.00"


def _matrix_rows(matrix: pd.DataFrame) -> list[tuple[str, list[tuple]]]:
    return [
        (idx, [(float(matrix.loc[idx, c]), FMT_PCT) for c in matrix.columns])
        for idx in matrix.index
    ]


def _backtest_rows(bt: dict) -> list[tuple[str, list[tuple]]]:
    strats = list(bt.keys())
    return [
        ("# Trades", [(bt[s]["n_trades"], FMT_INT) for s in strats]),
        (
            "Wins / Losses",
            [
                (f"{bt[s]['n_wins']:,} / {bt[s]['n_losses']:,}", None)
                for s in strats
            ],
        ),
        ("Win Rate", [(bt[s]["win_rate"] / 100, FMT_PCT) for s in strats]),
        ("Avg P&L / Trade", [(bt[s]["avg_per_trade"], FMT_DOLLAR) for s in strats]),
        ("Cumulative Return", [(bt[s]["cum_pnl"], FMT_DOLLAR) for s in strats]),
        ("Sharpe Ratio", [(bt[s]["sharpe"], FMT_RATIO) for s in strats]),
        ("Max Drawdown", [(bt[s]["max_dd"], FMT_DOLLAR) for s in strats]),
    ]


def _write_pro_table(
    ws, row: int, col: int, width: int,
    title: str,
    headers: list[str],
    data_rows: list[tuple[str, list[tuple]]],
    highlight_rows: list[bool] | None = None,
) -> int:
    end_col = col + width - 1

    # Title bar
    cell = ws.cell(row=row, column=col, value=title)
    cell.font = FONT_TABLE_TITLE
    cell.fill = FILL_LIGHT_BLUE
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(
        start_row=row, start_column=col, end_row=row, end_column=end_col
    )
    ws.row_dimensions[row].height = 18
    row += 1

    # Column header row
    for j, h in enumerate(headers):
        cell = ws.cell(row=row, column=col + j, value=h)
        cell.font = FONT_COL_HEADER
        cell.fill = FILL_LIGHTER_BLUE
        cell.alignment = ALIGN_CENTER if j > 0 else ALIGN_LEFT
        cell.border = BORDER_CELL
    row += 1

    # Data rows (banded; optional red highlight)
    for i, (label, values) in enumerate(data_rows):
        band = FILL_BAND if i % 2 == 1 else None
        is_loss = bool(highlight_rows and highlight_rows[i])
        label_font = FONT_LABEL_RED if is_loss else FONT_LABEL
        data_font = FONT_DATA_RED if is_loss else FONT_DATA

        cell = ws.cell(row=row, column=col, value=label)
        cell.font = label_font
        cell.alignment = ALIGN_LEFT
        cell.border = BORDER_CELL
        if band:
            cell.fill = band

        for j, (val, fmt) in enumerate(values):
            cell = ws.cell(row=row, column=col + 1 + j, value=val)
            cell.font = data_font
            cell.alignment = ALIGN_RIGHT
            cell.border = BORDER_CELL
            if fmt:
                cell.number_format = fmt
            if band:
                cell.fill = band
        row += 1

    return row + 1  # blank spacer row


def _write_block(
    ws, start_row: int, start_col: int, width: int, block: dict
) -> int:
    name = block["name"]
    ticker = block["ticker"]
    end_col = start_col + width - 1
    row = start_row

    # Market header band (navy)
    cell = ws.cell(row=row, column=start_col, value=f"{name}   ({ticker})")
    cell.font = FONT_MARKET_HEADER
    cell.fill = FILL_NAVY
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(
        start_row=row, start_column=start_col, end_row=row, end_column=end_col
    )
    ws.row_dimensions[row].height = 22
    row += 1

    # Observation note
    obs_text = (
        f"Observations: {block['n_obs']:,}  |  "
        f"Up: {block['n_up']:,}   Down: {block['n_dn']:,}  |  "
        f"Base rate Up: {block['n_up'] / block['n_obs'] * 100:.2f}%"
    )
    cell = ws.cell(row=row, column=start_col, value=obs_text)
    cell.font = FONT_OBS
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(
        start_row=row, start_column=start_col, end_row=row, end_column=end_col
    )
    row += 2

    m1d = block["matrix_1d"]
    m1d_headers = ["From \\ To"] + list(m1d.columns)
    row = _write_pro_table(
        ws, row, start_col, len(m1d_headers),
        "1-Day Transition Matrix  —  P(s_t+1 | s_t)",
        m1d_headers,
        _matrix_rows(m1d),
    )

    m2d = block["matrix_2d"]
    m2d_headers = ["From (t-1, t)"] + list(m2d.columns)
    row = _write_pro_table(
        ws, row, start_col, len(m2d_headers),
        "2-Day Transition Matrix  —  P(s_t+1 | s_t-1, s_t)",
        m2d_headers,
        _matrix_rows(m2d),
    )

    bt = {k: block["backtests"][k] for k in ANALYSIS_STRATEGIES}
    bt_headers = ["Metric"] + list(bt.keys())
    row = _write_pro_table(
        ws, row, start_col, len(bt_headers),
        f"Binary-Market Backtest  —  ${BASE_BET}/Bet, 1:1 Payout",
        bt_headers,
        _backtest_rows(bt),
    )

    return row


def _write_pnl_sheet(
    wb, blocks: list[dict], strategy_name: str
) -> None:
    ws = wb.create_sheet("PnL")
    ws.sheet_view.showGridLines = False

    block_width = 3  # Date, Daily PnL, Cumulative PnL
    gap = 1
    n = len(blocks)
    last_col = 1 + (n - 1) * (block_width + gap) + (block_width - 1)

    # Column widths
    for i in range(n):
        c0 = 1 + i * (block_width + gap)
        ws.column_dimensions[get_column_letter(c0)].width = 14
        ws.column_dimensions[get_column_letter(c0 + 1)].width = 16
        ws.column_dimensions[get_column_letter(c0 + 2)].width = 18
        if i < n - 1:
            ws.column_dimensions[get_column_letter(c0 + block_width)].width = 3

    # Row 1 — sheet title
    cell = ws.cell(
        row=1, column=1, value=f"DAILY P&L   —   {strategy_name}"
    )
    cell.font = FONT_TITLE
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col)
    ws.row_dimensions[1].height = 28

    # Per-market tables
    for i, b in enumerate(blocks):
        c0 = 1 + i * (block_width + gap)
        end_c = c0 + block_width - 1

        # Row 3 — market header band
        cell = ws.cell(
            row=3, column=c0, value=f"{b['name']}   ({b['ticker']})"
        )
        cell.font = FONT_MARKET_HEADER
        cell.fill = FILL_NAVY
        cell.alignment = ALIGN_CENTER
        ws.merge_cells(start_row=3, start_column=c0, end_row=3, end_column=end_c)
        ws.row_dimensions[3].height = 22

        # Row 4 — column headers
        for j, h in enumerate(["Date", "Daily P&L", "Cumulative P&L"]):
            cell = ws.cell(row=4, column=c0 + j, value=h)
            cell.font = FONT_COL_HEADER
            cell.fill = FILL_LIGHTER_BLUE
            cell.alignment = ALIGN_CENTER
            cell.border = BORDER_CELL

        # Row 5+ — data
        daily_pnl = b["backtests"][strategy_name]["daily_pnl"]
        cum_pnl = daily_pnl.cumsum()
        for k, (date, dp, cp) in enumerate(
            zip(daily_pnl.index, daily_pnl.values, cum_pnl.values)
        ):
            r = 5 + k
            band = FILL_BAND if k % 2 == 1 else None

            cells = [
                (c0, date.to_pydatetime(), "yyyy-mm-dd", ALIGN_CENTER),
                (c0 + 1, float(dp), FMT_DOLLAR, ALIGN_RIGHT),
                (c0 + 2, float(cp), FMT_DOLLAR, ALIGN_RIGHT),
            ]
            for col, val, fmt, align in cells:
                cell = ws.cell(row=r, column=col, value=val)
                cell.font = FONT_DATA
                cell.number_format = fmt
                cell.alignment = align
                cell.border = BORDER_CELL
                if band:
                    cell.fill = band

    ws.freeze_panes = "A5"


def _period_winrate(group: pd.Series) -> float:
    pos = int((group > 0).sum())
    neg = int((group < 0).sum())
    total = pos + neg
    return pos / total if total > 0 else 0.0


def _period_aggregates(daily_pnl: pd.Series) -> dict:
    idx = daily_pnl.index
    yearly_sum = daily_pnl.groupby(idx.year).sum()
    monthly_sum = daily_pnl.groupby([idx.year, idx.month]).sum()
    return {
        "yearly_sum": yearly_sum,
        "yearly_cum": yearly_sum.cumsum(),
        "monthly_cum": monthly_sum.cumsum(),
        "yearly_wr": daily_pnl.groupby(idx.year).apply(_period_winrate),
        "monthly_wr": daily_pnl.groupby([idx.year, idx.month]).apply(
            _period_winrate
        ),
    }


def _write_pnl_by_period_sheet(
    wb, blocks: list[dict], strategy_name: str,
    base_strategy: str = PNL_BASE_STRATEGY,
) -> None:
    ws = wb.create_sheet("PnL by Period")
    ws.sheet_view.showGridLines = False

    # Per-market layout: each sub-table is 3 cols (period label + strategy + base).
    # [Cum P&L (3 cols)] [gap 1] [Win Rate (3 cols)] = 7 cols per market.
    sub_w = 3
    inner_gap = 1
    outer_gap = 2
    market_w = sub_w + inner_gap + sub_w  # 7
    n = len(blocks)
    last_col = 1 + (n - 1) * (market_w + outer_gap) + (market_w - 1)

    # Column widths
    for i in range(n):
        c0 = 1 + i * (market_w + outer_gap)
        ws.column_dimensions[get_column_letter(c0)].width = 12      # period label
        ws.column_dimensions[get_column_letter(c0 + 1)].width = 15  # strategy value
        ws.column_dimensions[get_column_letter(c0 + 2)].width = 15  # base value
        ws.column_dimensions[get_column_letter(c0 + 3)].width = 3   # inner gap
        ws.column_dimensions[get_column_letter(c0 + 4)].width = 12  # period label
        ws.column_dimensions[get_column_letter(c0 + 5)].width = 13  # strategy WR
        ws.column_dimensions[get_column_letter(c0 + 6)].width = 13  # base WR
        if i < n - 1:
            ws.column_dimensions[get_column_letter(c0 + 7)].width = 3
            ws.column_dimensions[get_column_letter(c0 + 8)].width = 3

    # Row 1 — main title
    cell = ws.cell(
        row=1, column=1,
        value=f"P&L BY PERIOD   —   {strategy_name}  vs  {base_strategy} (base)",
    )
    cell.font = FONT_TITLE
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col)
    ws.row_dimensions[1].height = 28

    for i, b in enumerate(blocks):
        c0 = 1 + i * (market_w + outer_gap)
        cum_col = c0
        wr_col = c0 + sub_w + inner_gap
        end_c = c0 + market_w - 1

        # Row 3 — market header band (spans entire market block)
        cell = ws.cell(
            row=3, column=c0, value=f"{b['name']}   ({b['ticker']})"
        )
        cell.font = FONT_MARKET_HEADER
        cell.fill = FILL_NAVY
        cell.alignment = ALIGN_CENTER
        ws.merge_cells(
            start_row=3, start_column=c0, end_row=3, end_column=end_c
        )
        ws.row_dimensions[3].height = 22

        # Aggregates for strategy and base (same daily index, aligned keys)
        agg = _period_aggregates(b["backtests"][strategy_name]["daily_pnl"])
        base = _period_aggregates(b["backtests"][base_strategy]["daily_pnl"])

        years = list(agg["yearly_cum"].index)
        months = list(agg["monthly_cum"].index)

        # Yearly section (row 5) — Cum P&L | Win Rate side by side
        yearly_row = 5
        yearly_loss_mask = (agg["yearly_sum"] < 0).tolist()

        end_row_cum = _write_pro_table(
            ws, yearly_row, cum_col, sub_w,
            "Cumulative P&L by Year",
            ["Year", strategy_name, base_strategy],
            [
                (str(y), [
                    (float(agg["yearly_cum"][y]), FMT_DOLLAR),
                    (float(base["yearly_cum"][y]), FMT_DOLLAR),
                ])
                for y in years
            ],
            highlight_rows=yearly_loss_mask,
        )
        _write_pro_table(
            ws, yearly_row, wr_col, sub_w,
            "Win Rate by Year",
            ["Year", strategy_name, base_strategy],
            [
                (str(y), [
                    (float(agg["yearly_wr"][y]), FMT_PCT),
                    (float(base["yearly_wr"][y]), FMT_PCT),
                ])
                for y in years
            ],
        )

        # Monthly section — Cum P&L | Win Rate side by side
        monthly_row = end_row_cum
        _write_pro_table(
            ws, monthly_row, cum_col, sub_w,
            "Cumulative P&L by Month",
            ["Month", strategy_name, base_strategy],
            [
                (f"{y}-{m:02d}", [
                    (float(agg["monthly_cum"][(y, m)]), FMT_DOLLAR),
                    (float(base["monthly_cum"][(y, m)]), FMT_DOLLAR),
                ])
                for (y, m) in months
            ],
        )
        _write_pro_table(
            ws, monthly_row, wr_col, sub_w,
            "Win Rate by Month",
            ["Month", strategy_name, base_strategy],
            [
                (f"{y}-{m:02d}", [
                    (float(agg["monthly_wr"][(y, m)]), FMT_PCT),
                    (float(base["monthly_wr"][(y, m)]), FMT_PCT),
                ])
                for (y, m) in months
            ],
        )

    ws.freeze_panes = "A5"


def export_xlsx(blocks: list[dict], path: Path, window_label: str) -> None:
    # Preserve any non-managed sheets (e.g. "Iterations OOS") by editing the
    # existing workbook in place rather than recreating it from scratch.
    if path.exists():
        wb = load_workbook(path)
        for sname in MANAGED_SHEETS:
            if sname in wb.sheetnames:
                del wb[sname]
    else:
        wb = Workbook()
        del wb[wb.active.title]  # drop the default empty sheet

    ws = wb.create_sheet("Markov Analysis", 0)
    ws.sheet_view.showGridLines = False

    block_width = 4  # Metric label + 3 strategy columns
    gap = 1
    n = len(blocks)
    last_col = 1 + (n - 1) * (block_width + gap) + (block_width - 1)

    # Column widths
    for i in range(n):
        c0 = 1 + i * (block_width + gap)
        ws.column_dimensions[get_column_letter(c0)].width = 26  # labels
        for j in range(1, block_width):
            ws.column_dimensions[get_column_letter(c0 + j)].width = 20
        if i < n - 1:
            ws.column_dimensions[get_column_letter(c0 + block_width)].width = 3

    # Row 1 — main title
    cell = ws.cell(
        row=1, column=1,
        value="MARKOV CHAIN ANALYSIS   —   S&P 500 & NASDAQ",
    )
    cell.font = FONT_TITLE
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col)
    ws.row_dimensions[1].height = 28

    # Row 2 — subtitle
    cell = ws.cell(
        row=2, column=1,
        value="Daily Transition Probabilities & Binary-Market Backtest",
    )
    cell.font = FONT_SUBTITLE
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=last_col)

    # Row 3 — window / generation date
    gen_date = pd.Timestamp.today().strftime("%Y-%m-%d")
    cell = ws.cell(
        row=3, column=1,
        value=f"{window_label}    |    Generated: {gen_date}",
    )
    cell.font = FONT_META
    cell.alignment = ALIGN_CENTER
    ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=last_col)

    # Blocks (start at row 5)
    block_start_row = 5
    end_row = block_start_row
    for i, b in enumerate(blocks):
        c0 = 1 + i * (block_width + gap)
        end_row = max(end_row, _write_block(ws, block_start_row, c0, block_width, b))

    # Footer note
    footer_row = end_row + 1
    cell = ws.cell(
        row=footer_row, column=1,
        value=(
            "Source: Yahoo Finance via yfinance.  States: Up (close-to-close return >= 0), "
            "Down (otherwise).  Backtest assumes 1:1 binary payout, no transaction costs "
            "or bid/ask spread.  Past results not indicative of future performance."
        ),
    )
    cell.font = FONT_FOOTER
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.merge_cells(
        start_row=footer_row, start_column=1, end_row=footer_row, end_column=last_col
    )
    ws.row_dimensions[footer_row].height = 28

    # Freeze the title section
    ws.freeze_panes = "A5"

    # PnL detail sheets for the VIX_ZSCORE strategy
    _write_pnl_sheet(wb, blocks, strategy_name=PNL_STRATEGY)
    _write_pnl_by_period_sheet(wb, blocks, strategy_name=PNL_STRATEGY)

    # Keep managed sheets at the front; preserve order of any others after.
    front = [s for s in MANAGED_SHEETS if s in wb.sheetnames]
    rest = [s for s in wb.sheetnames if s not in MANAGED_SHEETS]
    wb._sheets = [wb[s] for s in front + rest]

    wb.save(path)


def main() -> None:
    end = pd.Timestamp.today().normalize()
    # Snap start to Jan 1 of the oldest year so the first year is fully covered.
    start = (end - pd.DateOffset(years=YEARS)).replace(month=1, day=1)
    console.print(
        f"[bold]Window:[/bold] {start.date()} -> {end.date()}  (~{YEARS} years)\n"
    )

    vix_df = yf.download(
        VIX_TICKER, start=start, end=end, progress=False, auto_adjust=True
    )
    vix = vix_df["Close"].squeeze()

    blocks = [
        compute_block(name, t, start, end, vix) for name, t in TICKERS.items()
    ]

    layout = Table.grid(padding=(0, 4))
    for _ in blocks:
        layout.add_column()
    layout.add_row(*[render_block(b) for b in blocks])
    console.print(layout)

    out_path = Path(__file__).parent / "markov_results.xlsx"
    window_label = (
        f"Window: {start.date()} -> {end.date()}  (~{YEARS} years)"
    )
    export_xlsx(blocks, out_path, window_label)
    console.print(f"\n[bold green]Saved:[/bold green] {out_path}")


if __name__ == "__main__":
    main()
