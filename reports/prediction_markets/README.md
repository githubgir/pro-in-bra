# Learning from Prediction Markets: Polymarket and the Trump trades

**The headline replicates.** A one-point rise in Trump's Polymarket price is followed by 12.8 bp of next-day return on the Trump trades (t = 12.7); the paper reports 13.1 bp (t = 14.6). There is no sign that the assets lead Polymarket.

**The evidence is much thinner than that t-statistic suggests.** Two things carry it:

- *Election night.* On 5 November the price rose 38 points as votes were counted, and the Trump trades returned 5.3% the next day. No other trading day moved more than 5 points. Without that signal the slope is similar, 11.6 bp, but its t-statistic falls to 2.7. The paper notes the jump in its appendix (Table A.9) and keeps it in the headline estimate. That reaction is the result becoming known while US stocks were closed, not stocks learning from a prediction market during the campaign.
- *One microcap.* Drop Phunware as well and the slope is 6.0 bp (t = 1.4). Yahoo shows it up 453% on 16 January 2024 and down 61% the next day; I could not check that price against a second source.

## Next-day returns on Polymarket price changes (paper Table 2)

|                                          |   t+1 |   t+1 t-stat |    t+2 |   t+2 t-stat |    t+3 |   t+3 t-stat |   days |
|:-----------------------------------------|------:|-------------:|-------:|-------------:|-------:|-------------:|-------:|
| Full sample: All Trump trades            | 0.128 |       12.661 | -0.007 |       -0.334 |  0.001 |        0.060 |    211 |
| Full sample: Connected                   | 0.440 |        3.104 | -0.189 |       -1.706 |  0.010 |        0.135 |    211 |
| Full sample: Not connected               | 0.097 |        5.699 |  0.010 |        0.669 |  0.000 |        0.008 |    211 |
| Without election night: All Trump trades | 0.116 |        2.680 |  0.110 |        2.004 | -0.039 |       -0.477 |    210 |
| Without election night: Connected        | 0.921 |        2.455 |  0.348 |        1.116 | -0.199 |       -0.529 |    210 |
| Without election night: Not connected    | 0.038 |        0.953 |  0.087 |        1.937 | -0.023 |       -0.379 |    210 |

Pooled regressions of signed log returns on the change in Trump's price. Driscoll-Kraay t-statistics, five lags. Paper, full sample: 0.131 at t+1 for all assets, 0.418 connected, 0.104 not connected; -0.235 at t+2 for connected.

![Next-day Trump-trade return against the Polymarket change, with and without election night](one_night.png)

## Other windows, samples and the placebo: slope at t+1

|                                          |   t+1, full |   t+1 t-stat, full |   t+1, no election night |   t+1 t-stat, no election night |
|:-----------------------------------------|------------:|-------------------:|-------------------------:|--------------------------------:|
| midnight to midnight                     |       0.128 |             12.661 |                    0.116 |                           2.680 |
| midnight to midnight, weekends folded in |       0.116 |              7.235 |                    0.079 |                           2.198 |
| 9am to 9am                               |       0.129 |             12.536 |                    0.124 |                           2.513 |
| 9am to 9am, weekends folded in           |       0.114 |              7.097 |                    0.075 |                           2.262 |
| 4pm to 4pm                               |       0.130 |              2.488 |                    0.094 |                           2.281 |
| 4pm to 4pm, weekends folded in           |       0.080 |              1.932 |                    0.056 |                           1.632 |
| from 1 April                             |       0.129 |             13.793 |                    0.116 |                           2.717 |
| from 21 July                             |       0.134 |             14.856 |                    0.149 |                           2.607 |
| without Phunware                         |       0.109 |              7.160 |                    0.060 |                           1.440 |
| without Phunware and DJT                 |       0.105 |              5.788 |                    0.043 |                           0.983 |
| placebo ETFs                             |      -0.022 |             -3.820 |                   -0.012 |                          -0.476 |

'Weekends folded in' uses the whole move since the previous trading day. Placebo ETFs: XLU, XLP, VNQ, MUB, USMV.

## Do the Trump trades lead Polymarket instead?

|                   |   yesterday's return |     t |   two days ago |     t  |
|:------------------|---------------------:|------:|---------------:|-------:|
| full              |                0.015 | 0.212 |         -0.014 | -0.153 |
| no election night |                0.062 | 1.224 |          0.046 |  0.619 |

Polymarket change on the two previous days' average Trump-trade return.

## Trading strategy, 1 April to 5 November 2024

|                                           |   ann_return |   ann_vol |   sharpe |   t_stat_nw |   max_drawdown |   hit_rate |   skew |   n_periods |
|:------------------------------------------|-------------:|----------:|---------:|------------:|---------------:|-----------:|-------:|------------:|
| Polymarket signal, 0 bps                  |        0.247 |     0.095 |    2.592 |       1.715 |         -0.050 |      0.527 |  0.714 |         150 |
| Polymarket signal, 5 bps                  |        0.205 |     0.095 |    2.155 |       1.416 |         -0.054 |      0.513 |  0.741 |         150 |
| Always long Trump trades, 0 bps           |        0.132 |     0.129 |    1.025 |       0.706 |         -0.092 |      0.523 | -0.317 |         153 |
| Always long Trump trades, 5 bps           |        0.130 |     0.129 |    1.006 |       0.693 |         -0.092 |      0.523 | -0.317 |         153 |
| Polymarket signal without Phunware, 5 bps |        0.111 |     0.088 |    1.261 |       0.869 |         -0.057 |      0.500 |  0.519 |         150 |

Five-day EMA of price changes, 60-day percentile rank, scaled to [-1, 1], traded one day later, equal weights. The paper reports a Sharpe ratio of 1.95, 18.9% annualised return, 9.7% volatility and a 4.6% drawdown before costs. This window is before election night, but it is only 150 days, so the Sharpe ratio's standard error is about 1.3. The connected stocks earn most of the return.

![Cumulative return of the Polymarket strategy after costs](strategy.png)

## The same signal by asset category, before costs

|                      |   ann_return |   ann_vol |   sharpe |   t_stat_nw |   max_drawdown |   hit_rate |   skew |   n_periods |
|:---------------------|-------------:|----------:|---------:|------------:|---------------:|-----------:|-------:|------------:|
| Bank                 |        0.261 |     0.158 |    1.652 |       1.100 |         -0.117 |      0.467 |  1.651 |         150 |
| Bond ETF             |        0.013 |     0.047 |    0.278 |       0.194 |         -0.038 |      0.487 |  0.354 |         150 |
| Connected            |        1.840 |     0.517 |    3.559 |       2.244 |         -0.240 |      0.567 |  0.618 |         150 |
| Currency & commodity |        0.078 |     0.110 |    0.706 |       0.548 |         -0.050 |      0.540 |  0.663 |         150 |
| Equity ETF           |        0.061 |     0.103 |    0.587 |       0.439 |         -0.080 |      0.493 |  1.059 |         150 |

## Informed wallets

|                        |   hindsight |   live |              paper |
|:-----------------------|------------:|-------:|-------------------:|
| informed buyers        |         837 |    118 |                529 |
| informed sellers       |        3695 |    887 |               3019 |
| share of dollar volume |        6.9% |   2.8% | about 14% per side |

Informed: at least 20 market orders on a side, above-median volume, and size-weighted 24 to 48 hour returns 200 bp above that side's average. *Hindsight* labels use returns after the trade, as the paper does. *Live* labels use only outcomes already known at the start of each week.

## Price impact of net flow, per million contracts (paper Table 5)

|                                                      |   informed slope |   informed t |   uninformed slope |   uninformed t |
|:-----------------------------------------------------|-----------------:|-------------:|-------------------:|---------------:|
| hindsight labels: same day: full                     |            0.019 |        1.874 |              0.004 |          2.339 |
| hindsight labels: same day: no election night        |            0.005 |        2.577 |              0.001 |          1.134 |
| hindsight labels: next day: full                     |            0.016 |        1.667 |              0.005 |          1.077 |
| hindsight labels: next day: no election night        |            0.005 |        2.136 |             -0.001 |         -1.684 |
| live labels, from April: same day: full              |           -0.031 |       -4.931 |              0.002 |          1.210 |
| live labels, from April: same day: no election night |            0.004 |        0.858 |              0.001 |          1.041 |
| live labels, from April: next day: full              |           -0.055 |       -1.664 |              0.006 |          1.540 |
| live labels, from April: next day: no election night |            0.004 |        0.965 |             -0.001 |         -0.722 |

Newey-West, five lags. The paper reports 1.006 informed and 0.257 uninformed on the day, then 0.733 and -0.203 the next day. Hindsight labels pick wallets because the price later moved their way, so their next-day effect is partly built in; live labels remove that. The paper's units do not appear to match its description, so compare signs and t-statistics, not sizes.

## Spillover from informed and uninformed price moves (paper Table 6)

|                               |    t+1 |   t+1 t-stat |    t+2 |   t+2 t-stat |    t+3 |   t+3 t-stat |   t+1 to t+3 |   t+1 to t+3 t-stat |   days |
|:------------------------------|-------:|-------------:|-------:|-------------:|-------:|-------------:|-------------:|--------------------:|-------:|
| full: informed                |  0.070 |        1.159 | -0.017 |       -0.326 |  0.026 |        0.752 |        0.079 |               1.886 |    211 |
| full: uninformed              | -0.012 |       -0.788 | -0.015 |       -0.681 | -0.001 |       -0.113 |       -0.029 |              -1.073 |    211 |
| no election night: informed   | -0.000 |       -0.003 |  0.011 |        0.258 |  0.026 |        0.591 |        0.037 |               0.529 |    210 |
| no election night: uninformed | -0.026 |       -2.155 | -0.010 |       -0.479 | -0.001 |       -0.103 |       -0.037 |              -1.222 |    210 |

Ten-minute moves attributed to the only trader type on the right side: 5% informed, 56% uninformed, 5% both and 34% neither (the last two dropped). The paper reports 0.196 informed and 0.074 uninformed at t+1; 0.274 and 0.076 over three days.
