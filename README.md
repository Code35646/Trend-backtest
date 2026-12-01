# Trend-following backtest: FTSE 100 and Brent crude

A Python backtest of two trend-following rules on the FTSE 100 and Brent crude, compared with buy-and-hold, with and without volatility targeting. The notebook goes through it one stage at a time, from loading the data to the robustness checks.

## What it tests

| Strategy | Rule |
|---|---|
| Buy and hold | Always fully invested |
| MA crossover | Invested when the 50-day moving average is above the 200-day, otherwise in cash |
| 12-1 momentum | Invested when the return from 12 months ago to 1 month ago is positive, otherwise in cash |
| Vol-targeted versions | Same signals, with position size scaled to aim for 10% annual volatility |

Each strategy is measured on annual return, volatility, Sharpe ratio, Sortino ratio, maximum drawdown, Calmar ratio, worst calendar year and turnover.

## How the backtest avoids the usual mistakes

- A signal calculated at one day's close only trades on the next day's return, so the backtest never uses information it wouldn't have had.
- Every change in position pays a trading cost (5 basis points per unit of capital by default).
- Cash earns a 2% risk-free rate, and any position above 100% borrows at the same rate.
- Vol-targeted positions are only resized when they drift more than 10% from the ideal size, to keep trading realistic.
- A built-in check confirms that an always-invested signal reproduces buy-and-hold exactly.

## Robustness checks

- **In-sample vs out-of-sample:** results reported separately before and after 2015.
- **Parameter sensitivity:** Sharpe ratio across 17 combinations of fast and slow moving-average windows.
- **Cost sensitivity:** Sharpe ratio with trading costs from 0 to 50 basis points.
- **Rolling 3-year Sharpe ratio:** shows whether performance is steady or comes from a few episodes.

## Results

*To be added after the first full run.*

<!--
![FTSE 100](results/ftse_equity.png)
![Brent crude](results/brent_equity.png)
-->

## Running it

```bash
git clone https://github.com/<your-username>/trend-backtest.git
cd trend-backtest
pip install -r requirements.txt
```

Then either open the notebook:

```bash
jupyter notebook backtest.ipynb
```

or run everything from the command line:

```bash
python backtest.py --all --split 2015-01-01
```

The command line version prints every table and saves the charts, CSV files and an HTML report to `results/`. Settings like `--fast`, `--slow`, `--target-vol` and `--cost-bps` can all be changed; `python backtest.py --help` lists them.

## Files

```
backtest.ipynb      walkthrough notebook
backtest.py         all strategy, backtest and reporting code
requirements.txt
data/               price data cached on first run (not committed)
results/            charts, CSV tables and report.html
```

## Data

Daily prices from Yahoo Finance through `yfinance`: `^FTSE` for the FTSE 100 and `BZ=F` for Brent, from January 2000.

## Limitations

- `^FTSE` is a price index, so it leaves out dividends. Buy-and-hold is understated by roughly the dividend yield, about 3 to 4% a year. The trend strategies lose the same dividends whenever they are invested, so the comparison is fair in direction but understates returns for all of them.
- `BZ=F` is Yahoo's continuous front-month futures series. Roll yield is in the price series but isn't modelled separately.
- Trades happen at the daily close with a flat cost. Slippage and market impact are ignored.
- One equity index and one commodity. Trend-following is usually run across dozens of markets at once, where the diversification does a lot of the work.

## Possible extensions

- Run the same rules across several asset classes and combine them into one portfolio
- Allow short positions as well as cash
- Use a dividend-inclusive FTSE series, such as the iShares ISF.L ETF
