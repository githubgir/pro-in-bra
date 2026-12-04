# US Equity Market Risk Meter

A Python implementation of the four-signal "market risk meter" described in a public LinkedIn post
(Kurtis Hemmerling): each signal adds one point to a 0–4 score; **stay invested at 0–2, move to cash at 3–4**.
Built only on free data, with a daily backtest on SPY and a self-contained HTML dashboard.

| # | Signal (post) | Implementation (all parameters in `risk_meter/signals.py::Params`) |
|---|---|---|
| 1 | Rising volatility: VIX and 3-month VIX above normal and climbing | `^VIX` and `^VIX3M` each > 252d median **and** > 10d SMA |
| 2 | Breadth weakening: fewer stocks in uptrends, or participation dropping fast | % of S&P 500 members above 200d SMA < 50%, **or** % above 50d SMA falls > 20 pts in 10d |
| 3 | Market volatility: individual stocks swinging more than usual | cross-sectional median 21d realised vol > 1.25× its 252d median |
| 4 | Credit stress: junk yields rising faster than Treasury yields | 42d log return of HYG − IEF < 0 (HY spread widening); FRED ICE BofA HY − 10y shown as a cross-check |

## Data (free, no API keys)
- Yahoo Finance via `yfinance`: SPY, ^GSPC, ^VIX, ^VIX3M, HYG, IEF, ^IRX, and prices of current S&P 500 members
- FRED CSV endpoint: `BAMLH0A0HYM2EY`, `BAMLH0A0HYM2`, `DGS10`, `DGS5`
- Wikipedia: current S&P 500 constituent list

## Run
```bash
pip install -r requirements.txt
python -m risk_meter.run            # uses 12h cache in data/cache/
python -m risk_meter.run --refresh  # re-download
python -m risk_meter.run --freq W --threshold 4 --cost 10
```
Outputs in `reports/`: `dashboard_standalone.html` (open directly), `dashboard/index.html` + `data.json`
(for hosting), `signals.csv`, `backtest_daily.csv`, `performance.csv`, `robustness.csv`.

## Backtest conventions
- Signal at close *t*, position changes at close *t+1* (no look-ahead); 5 bp one-way per switch.
- Equity leg: SPY adjusted close (total return). Cash: 13-week T-bill yield (^IRX) accrued daily.
- Benchmarks: buy & hold SPY, 10-month SMA timing, T-bills. Robustness grid over threshold (2/3/4, graded),
  rebalance frequency (daily/weekly/monthly) and each signal on its own.

## Caveats
- **Survivorship bias**: breadth and single-stock vol use *today's* members back in time.
- Sample starts mid-2007 (VIX3M/HYG history + 1y warm-up): only a few true bear markets.
- Thresholds are not given in the post; the defaults are reasonable choices, not optimised ones.

## Layout
```
risk_meter/data.py       free data loaders + cache
risk_meter/signals.py    the four signals and score
risk_meter/backtest.py   overlay backtest, stats, 10m-SMA benchmark
risk_meter/report.py     analytics + dashboard payload
risk_meter/run.py        CLI
risk_meter/templates/dashboard.html
```
