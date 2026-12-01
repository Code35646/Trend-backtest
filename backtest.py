"""
Trend-following backtest on FTSE 100 and Brent crude: MA crossover, momentum,
and volatility-targeted versions of each, compared with buy-and-hold.

Usage
-----
    pip install pandas numpy matplotlib yfinance
    python backtest.py --all                # both assets + results/report.html
    python backtest.py --asset brent        # one asset, printed to the terminal
    python backtest.py --csv prices.csv     # any CSV with Date and Close columns
    python backtest.py --all --split 2015-01-01 --target-vol 0.12

Strategies
----------
- Buy and hold: always fully invested.
- MA crossover: long when the fast moving average is above the slow one, else cash.
- Momentum: long when the trailing 12-month return (skipping the latest month)
  is positive, else cash.
- Vol-targeted versions: same signal, but position size is scaled so that
  expected volatility is roughly constant:
      size = target vol / trailing 20-day realised vol, capped at --max-lev
  Buy and hold also gets a vol-targeted version, so you can separate the effect
  of the signal from the effect of the sizing.

Every position uses only information available at the previous close, trading
costs are charged on every change in position size, and cash earns --rf.
"""

import argparse
import base64
import io
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TICKERS = {"ftse": "^FTSE", "brent": "BZ=F"}
NAMES = {"ftse": "FTSE 100", "brent": "Brent crude (front-month futures)"}
TRADING_DAYS = 252

COLORS = {
    "Buy and hold": "#7a7a7a",
    "MA crossover": "#1f5fa8",
    "Momentum": "#c4632a",
    "Buy and hold (vol target)": "#b0b0b0",
    "MA crossover (vol target)": "#6fa0d8",
    "Momentum (vol target)": "#e8a072",
}
STYLES = {k: ("--" if "vol target" in k else "-") for k in COLORS}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_prices(asset: str, start: str, end: str | None, csv: str | None) -> pd.Series:
    if csv:
        df = pd.read_csv(csv, parse_dates=["Date"], index_col="Date")
        col = "Adj Close" if "Adj Close" in df.columns else "Close"
        prices = df[col]
    else:
        try:
            import yfinance as yf
        except ImportError:
            sys.exit("yfinance not installed. Run: pip install yfinance  (or pass --csv)")
        df = yf.download(TICKERS[asset], start=start, end=end,
                         auto_adjust=True, progress=False)
        if df.empty:
            sys.exit(f"No data returned for {TICKERS[asset]}")
        prices = df["Close"]
        if isinstance(prices, pd.DataFrame):  # newer yfinance returns a 1-col frame
            prices = prices.iloc[:, 0]

    prices = prices.sort_index().astype(float)
    prices = prices[prices > 0].dropna()  # Brent futures have the odd bad print
    prices.name = "price"
    return prices


# ----------------------------------------------------------------------------
# Signals and sizing. Everything here uses data up to and including day t;
# run_backtest shifts by one day before trading.
# ----------------------------------------------------------------------------
def ma_crossover_signal(prices: pd.Series, fast: int, slow: int) -> pd.Series:
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    signal = (fast_ma > slow_ma).astype(float)
    signal[slow_ma.isna()] = np.nan
    return signal


def momentum_signal(prices: pd.Series, lookback: int, skip: int) -> pd.Series:
    past_return = prices.shift(skip) / prices.shift(lookback) - 1
    signal = (past_return > 0).astype(float)
    signal[past_return.isna()] = np.nan
    return signal


def always_long(prices: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=prices.index)


def vol_target(signal: pd.Series, prices: pd.Series, target: float,
               window: int, max_lev: float, band: float) -> pd.Series:
    """Scale the signal to a volatility target. To avoid trading every day on
    tiny changes, the size is only reset when the ideal size moves more than
    `band` away from the current one (or the signal itself flips)."""
    realised = prices.pct_change().rolling(window).std() * np.sqrt(TRADING_DAYS)
    ideal = (signal * (target / realised).clip(upper=max_lev)).to_numpy()
    sig = signal.to_numpy()

    out = np.full(len(ideal), np.nan)
    current = np.nan
    for i, (want, s) in enumerate(zip(ideal, sig)):
        if np.isnan(want):
            continue
        if np.isnan(current) or s == 0 or current == 0 or abs(want - current) > band:
            current = want
        out[i] = current
    return pd.Series(out, index=signal.index)


# ----------------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------------
def run_backtest(prices: pd.Series, signal: pd.Series, cost_bps: float,
                 rf_annual: float) -> pd.DataFrame:
    daily_ret = prices.pct_change()
    position = signal.shift(1)                 # trade on the next day
    turnover = position.diff().abs()           # fraction of capital traded
    costs = turnover * cost_bps / 10_000

    # unused capital earns the risk-free rate; size above 1 borrows at it
    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS) - 1
    strat_ret = position * daily_ret + (1 - position) * rf_daily - costs

    return pd.DataFrame({
        "position": position,
        "asset_ret": daily_ret,
        "strat_ret": strat_ret,
        "turnover": turnover,
    }).dropna()


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def metrics(bt: pd.DataFrame, rf_annual: float) -> dict:
    r = bt["strat_ret"]
    n_years = len(r) / TRADING_DAYS
    total = (1 + r).prod()
    cagr = total ** (1 / n_years) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)

    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS) - 1
    excess = r - rf_daily
    sharpe = excess.mean() / excess.std() * np.sqrt(TRADING_DAYS) if excess.std() > 0 else np.nan
    downside = excess[excess < 0].std() * np.sqrt(TRADING_DAYS)
    sortino = excess.mean() * TRADING_DAYS / downside if downside > 0 else np.nan

    dd = drawdown_series(r)
    mdd = dd.min()
    trough = dd.idxmin()
    peak = (1 + r).cumprod().loc[:trough].idxmax()

    invested = bt["position"] > 0
    rebalances = bt["turnover"] > 1e-9
    return {
        "Total return": total - 1,
        "Annual return (CAGR)": cagr,
        "Annual volatility": vol,
        "Sharpe ratio": sharpe,
        "Sortino ratio": sortino,
        "Max drawdown": mdd,
        "Calmar ratio": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Drawdown peak": peak.date(),
        "Drawdown trough": trough.date(),
        "Worst year": ((1 + r).groupby(r.index.year).prod() - 1).min(),
        "Positive days (invested)": (r[invested] > 0).mean() if invested.any() else np.nan,
        "Time in market": invested.mean(),
        "Average exposure": bt["position"].mean(),
        "Annual turnover": bt["turnover"].sum() / n_years,
        "Rebalances per year": rebalances.sum() / n_years,
    }


PCT_ROWS = {"Total return", "Annual return (CAGR)", "Annual volatility", "Max drawdown",
            "Worst year", "Positive days (invested)", "Time in market", "Average exposure"}
KEY_ROWS = ["Annual return (CAGR)", "Annual volatility", "Sharpe ratio", "Max drawdown"]


def fmt(row: str, v):
    if isinstance(v, float) and np.isnan(v):
        return "-"
    if row in PCT_ROWS:
        return f"{v:.1%}"
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}"
    return str(v)


def formatted(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy().astype(object)
    for row in out.index:
        out.loc[row] = [fmt(row, v) for v in table.loc[row]]
    return out


# ----------------------------------------------------------------------------
# Running one asset
# ----------------------------------------------------------------------------
def build_strategies(prices: pd.Series, a) -> dict[str, pd.DataFrame]:
    base = {
        "Buy and hold": always_long(prices),
        "MA crossover": ma_crossover_signal(prices, a.fast, a.slow),
        "Momentum": momentum_signal(prices, a.mom_lookback, a.mom_skip),
    }
    signals = dict(base)
    for name, sig in base.items():
        signals[f"{name} (vol target)"] = vol_target(sig, prices, a.target_vol, a.vol_window,
                                                     a.max_lev, a.rebal_band)

    bts = {name: run_backtest(prices, sig, a.cost_bps, a.rf) for name, sig in signals.items()}
    # buy and hold: no trading costs (you buy once)
    bts["Buy and hold"]["strat_ret"] = bts["Buy and hold"]["asset_ret"]

    # common start date so every strategy covers exactly the same period
    start = max(bt.index[0] for bt in bts.values())
    return {name: bt.loc[start:] for name, bt in bts.items()}


def summary_table(bts: dict, rf: float, period=slice(None)) -> pd.DataFrame:
    return pd.DataFrame({name: metrics(bt.loc[period], rf) for name, bt in bts.items()})


def sensitivity_grid(prices, a) -> pd.DataFrame:
    fasts, slows = [10, 20, 50, 100], [50, 100, 150, 200, 250]
    grid = pd.DataFrame(index=fasts, columns=slows, dtype=float)
    for f in fasts:
        for s in slows:
            if f < s:
                bt = run_backtest(prices, ma_crossover_signal(prices, f, s), a.cost_bps, a.rf)
                grid.loc[f, s] = metrics(bt, a.rf)["Sharpe ratio"]
    grid.index.name = "fast \\ slow"
    return grid


def cost_sensitivity(prices, a) -> pd.DataFrame:
    rows = {}
    for c in [0, 5, 10, 25, 50]:
        b = argparse.Namespace(**{**vars(a), "cost_bps": c})
        bts = build_strategies(prices, b)
        rows[f"{c} bps"] = {k: metrics(v, a.rf)["Sharpe ratio"] for k, v in bts.items()
                            if k != "Buy and hold"}
    return pd.DataFrame(rows).T


def run_asset(key: str, a, csv=None) -> dict:
    name = NAMES[key] + (" (from CSV)" if csv else "")
    prices = load_prices(key, a.start, a.end, csv)
    bts = build_strategies(prices, a)
    start, end = next(iter(bts.values())).index[[0, -1]]

    res = {
        "key": key, "name": name, "prices": prices, "bts": bts,
        "start": start.date(), "end": end.date(),
        "table": summary_table(bts, a.rf),
        "grid": sensitivity_grid(prices, a),
        "costs": cost_sensitivity(prices, a),
        "yearly": pd.DataFrame({k: (1 + v["strat_ret"]).groupby(v.index.year).prod() - 1
                                for k, v in bts.items()}),
    }
    if a.split:
        split = pd.Timestamp(a.split)
        res["in_sample"] = summary_table(bts, a.rf, slice(None, split - pd.Timedelta(days=1)))
        res["out_sample"] = summary_table(bts, a.rf, slice(split, None))
    return res


def print_asset(res: dict, a):
    print(f"\n{'=' * 80}\n{res['name']}: {res['start']} to {res['end']}\n{'=' * 80}")
    print(formatted(res["table"]).to_string())
    if "in_sample" in res:
        print(f"\nIn-sample (before {a.split}):")
        print(formatted(res["in_sample"].loc[KEY_ROWS]).to_string())
        print(f"\nOut-of-sample (from {a.split}):")
        print(formatted(res["out_sample"].loc[KEY_ROWS]).to_string())
    print("\nMA crossover Sharpe ratio across window choices:")
    print(res["grid"].round(2).to_string(na_rep="-"))
    print("\nSharpe ratio at different trading costs:")
    print(res["costs"].round(2).to_string())


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def equity_figure(res: dict, which: list[str]):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for name in which:
        r = res["bts"][name]["strat_ret"]
        axes[0].plot((1 + r).cumprod(), label=name, color=COLORS[name], ls=STYLES[name], lw=1.3)
        axes[1].plot(drawdown_series(r) * 100, color=COLORS[name], ls=STYLES[name], lw=1)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Growth of £1 (log scale)")
    axes[0].set_title(res["name"])
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_ylabel("Drawdown (%)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def rolling_sharpe_figure(res: dict, rf: float, window: int = 756):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    rf_daily = (1 + rf) ** (1 / TRADING_DAYS) - 1
    for name in ["Buy and hold", "MA crossover", "Momentum"]:
        ex = res["bts"][name]["strat_ret"] - rf_daily
        rs = ex.rolling(window).mean() / ex.rolling(window).std() * np.sqrt(TRADING_DAYS)
        ax.plot(rs, label=name, color=COLORS[name], lw=1.2)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(f"{res['name']}: rolling 3-year Sharpe ratio")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def save_fig(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# HTML report
# ----------------------------------------------------------------------------
CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1000px;
margin:40px auto;padding:0 20px;color:#222;line-height:1.5}
h1{font-size:26px;margin-bottom:4px} h2{font-size:20px;margin-top:44px;
border-bottom:1px solid #ddd;padding-bottom:4px} h3{font-size:15px;margin-top:24px}
table{border-collapse:collapse;font-size:13px;margin:8px 0 16px}
th,td{padding:4px 10px;text-align:right;border-bottom:1px solid #eee}
th:first-child,td:first-child{text-align:left} thead th{border-bottom:2px solid #999}
img{max-width:100%} .meta{color:#666;font-size:13px} .note{font-size:13px;color:#444}
"""


def html_table(df: pd.DataFrame) -> str:
    return df.to_html(border=0, na_rep="-", escape=True)


def write_report(results: list[dict], a, path: str):
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Trend-following backtest</title>"
             f"<style>{CSS}</style></head><body>",
             "<h1>Trend-following backtest: FTSE 100 and Brent crude</h1>",
             f"<p class='meta'>Generated {date.today():%d %B %Y}. MA crossover {a.fast}/{a.slow} days; "
             f"momentum {a.mom_lookback} days skipping the latest {a.mom_skip}; "
             f"vol target {a.target_vol:.0%} using {a.vol_window}-day realised vol, max size {a.max_lev:g}x, "
             f"resized when off by more than {a.rebal_band:.0%}; "
             f"trading cost {a.cost_bps:g} bps per unit traded; cash and borrowing at {a.rf:.1%}.</p>"]

    # headline comparison across assets
    head = {}
    for res in results:
        for strat in res["table"].columns:
            head[(res["name"], strat)] = res["table"].loc[KEY_ROWS, strat]
    head = pd.DataFrame(head).T
    parts += ["<h2>Headline results</h2>", html_table(formatted(head.T).T)]

    for res in results:
        parts.append(f"<h2>{res['name']}</h2><p class='meta'>{res['start']} to {res['end']}</p>")
        base = ["Buy and hold", "MA crossover", "Momentum"]
        parts.append(f"<img src='data:image/png;base64,{fig_to_base64(equity_figure(res, base))}'>")
        parts.append(f"<img src='data:image/png;base64,"
                     f"{fig_to_base64(equity_figure(res, list(COLORS)))}'>")
        parts.append(f"<img src='data:image/png;base64,{fig_to_base64(rolling_sharpe_figure(res, a.rf))}'>")
        parts += ["<h3>Full statistics</h3>", html_table(formatted(res["table"]))]
        if "in_sample" in res:
            parts += [f"<h3>In-sample (before {a.split})</h3>",
                      html_table(formatted(res["in_sample"].loc[KEY_ROWS])),
                      f"<h3>Out-of-sample (from {a.split})</h3>",
                      html_table(formatted(res["out_sample"].loc[KEY_ROWS]))]
        parts += ["<h3>MA crossover Sharpe ratio by window</h3>",
                  html_table(res["grid"].round(2)),
                  "<h3>Sharpe ratio at different trading costs</h3>",
                  html_table(res["costs"].round(2)),
                  "<h3>Calendar-year returns</h3>",
                  html_table(res["yearly"].map(lambda v: f"{v:.1%}"))]

    parts.append("<h2>Notes</h2><ul class='note'>"
                 "<li>^FTSE is a price index and leaves out dividends, so buy and hold is understated "
                 "by roughly the dividend yield.</li>"
                 "<li>BZ=F is a continuous front-month futures series from Yahoo Finance; roll effects "
                 "are not modelled separately.</li>"
                 "<li>Positions are set at each close and earn the next day's return, so no future "
                 "information is used.</li></ul></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def save_csvs(res: dict, prefix: str):
    res["table"].to_csv(f"{prefix}_summary.csv")
    res["yearly"].to_csv(f"{prefix}_yearly_returns.csv")
    res["grid"].to_csv(f"{prefix}_ma_sensitivity.csv")
    res["costs"].to_csv(f"{prefix}_cost_sensitivity.csv")
    save_fig(equity_figure(res, ["Buy and hold", "MA crossover", "Momentum"]), f"{prefix}_equity.png")
    save_fig(equity_figure(res, list(COLORS)), f"{prefix}_equity_voltarget.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="run FTSE 100 and Brent, write report.html")
    ap.add_argument("--asset", choices=TICKERS, default="ftse")
    ap.add_argument("--csv", help="CSV with Date and Close (or Adj Close) columns")
    ap.add_argument("--csv-brent", help="with --all and --csv: Brent CSV (--csv is then FTSE)")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--fast", type=int, default=50)
    ap.add_argument("--slow", type=int, default=200)
    ap.add_argument("--mom-lookback", type=int, default=252)
    ap.add_argument("--mom-skip", type=int, default=21)
    ap.add_argument("--target-vol", type=float, default=0.10, help="annual vol target, e.g. 0.10")
    ap.add_argument("--vol-window", type=int, default=20, help="days of realised vol")
    ap.add_argument("--max-lev", type=float, default=2.0, help="cap on position size")
    ap.add_argument("--rebal-band", type=float, default=0.10,
                    help="only resize when ideal size moves this far, e.g. 0.10 = 10%% of capital")
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--rf", type=float, default=0.02)
    ap.add_argument("--split", default=None, help="in/out-of-sample split date, e.g. 2015-01-01")
    ap.add_argument("--outdir", default="results", help="folder for charts, CSVs and report")
    ap.add_argument("--report", default="report.html")
    a = ap.parse_args()

    if a.all:
        runs = [("ftse", a.csv), ("brent", a.csv_brent)] if a.csv else [("ftse", None), ("brent", None)]
    else:
        runs = [(a.asset, a.csv)]

    os.makedirs(a.outdir, exist_ok=True)
    results = []
    for key, csv in runs:
        res = run_asset(key, a, csv)
        print_asset(res, a)
        save_csvs(res, os.path.join(a.outdir, key))
        results.append(res)

    if a.all:
        write_report(results, a, os.path.join(a.outdir, a.report))
        print(f"\nReport written to {os.path.join(a.outdir, a.report)}")
    print(f"CSV files and charts saved in {a.outdir}/")


if __name__ == "__main__":
    main()
