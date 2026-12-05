# PCA / OU Statistical Arbitrage: Backtest Report

Universe: 94 US large caps (fixed current list, so survivorship-biased). Data 2005-01-03 to 2025-11-28; trading from 2006-01-05.

Baseline: 252d PCA with Marchenko-Pastur factor count, 60d OU window, kappa > 252/30, thresholds 1.25 / 1.25 / 0.50 / 0.75, factor- and dollar-neutral closed-form weights, 5% raw position per name, fill at the next close, 2.5 bp half-spread, square-root impact (AUM $100m), 50.0 bp/yr borrow.

![equity](equity_curves.png)

## Variants

|                                         |   Sharpe (gross) |   Sharpe (net) |   Ann. ret net |   Ann. vol net |   Max DD net |   Avg gross lev |   Daily turnover |   Cost drag p.a. |
|:----------------------------------------|-----------------:|---------------:|---------------:|---------------:|-------------:|----------------:|-----------------:|-----------------:|
| Baseline (MP factors, lag 1, costs)     |            0.426 |         -0.408 |         -0.017 |          0.042 |       -0.347 |           0.722 |            0.324 |            0.035 |
| Same-close fill (lag 0, bid-ask bounce) |            0.438 |         -0.41  |         -0.017 |          0.041 |       -0.337 |           0.723 |            0.324 |            0.035 |
| Fixed K = 15 (paper)                    |            0.358 |         -1.016 |         -0.032 |          0.032 |       -0.495 |           0.799 |            0.442 |            0.044 |
| No regression intercept                 |            0.44  |         -0.452 |         -0.017 |          0.037 |       -0.351 |           0.642 |            0.312 |            0.033 |
| Drift-adjusted s-score                  |            0.424 |         -0.468 |         -0.025 |          0.054 |       -0.491 |           1.109 |            0.443 |            0.048 |
| No AR(1) bias correction                |            0.672 |          0.005 |          0     |          0.086 |       -0.356 |           1.815 |            0.504 |            0.057 |
| 10-day time stop                        |            0.395 |         -0.499 |         -0.02  |          0.04  |       -0.382 |           0.682 |            0.337 |            0.036 |
| Frictionless                            |            0.426 |          0.426 |          0.018 |          0.042 |       -0.104 |           0.722 |            0.324 |            0     |

## Baseline statistics

|              |    gross |      net |
|:-------------|---------:|---------:|
| ann_return   |    0.018 |   -0.017 |
| ann_vol      |    0.042 |    0.042 |
| sharpe       |    0.426 |   -0.408 |
| sortino      |    0.556 |   -0.53  |
| max_drawdown |   -0.104 |   -0.347 |
| calmar       |    0.171 |   -0.049 |
| hit_rate     |    0.516 |    0.491 |
| skew         |   -0.401 |   -0.479 |
| kurtosis     |   19.422 |   19.427 |
| worst_day    |   -0.037 |   -0.037 |
| n_days       | 5007     | 5007     |

### Calendar-year returns

|   Date | gross   | net     |
|-------:|:--------|:--------|
|   2006 | 4.05%   | 0.58%   |
|   2007 | 2.64%   | -0.78%  |
|   2008 | 6.93%   | 1.85%   |
|   2009 | -6.88%  | -11.46% |
|   2010 | 8.76%   | 4.88%   |
|   2011 | 2.54%   | -0.89%  |
|   2012 | -0.09%  | -3.35%  |
|   2013 | 4.44%   | 0.78%   |
|   2014 | -2.34%  | -5.40%  |
|   2015 | 1.10%   | -2.52%  |
|   2016 | -1.78%  | -5.13%  |
|   2017 | 2.67%   | -0.50%  |
|   2018 | 4.53%   | 1.18%   |
|   2019 | 1.33%   | -1.67%  |
|   2020 | 10.11%  | 5.53%   |
|   2021 | 5.68%   | 2.78%   |
|   2022 | -4.56%  | -7.35%  |
|   2023 | -0.99%  | -3.83%  |
|   2024 | -2.38%  | -5.46%  |
|   2025 | -0.12%  | -2.79%  |

### Cost breakdown (annualised, fraction of equity)

|        |   cost |
|:-------|-------:|
| spread | 0.0204 |
| impact | 0.0126 |
| borrow | 0.0018 |

### Leg attribution (gross, annualised)

|               |     pnl |
|:--------------|--------:|
| long_leg_ann  |  0.0692 |
| short_leg_ann | -0.0514 |

![diagnostics](diagnostics.png)

## Lo-MacKinlay decomposition of a simple contrarian strategy on the same universe

E[profit] = C (cross-serial) - O (own autocovariance) - sigma^2(mu) (mean dispersion), daily units.

|   lag |   N |   cross_serial_C |   own_autocov_minus_O |   mean_dispersion_minus |   expected_profit |   realised_mean_profit |
|------:|----:|-----------------:|----------------------:|------------------------:|------------------:|-----------------------:|
|     1 |  91 |        -1.66e-05 |              1.66e-05 |               -4.85e-08 |         -7.63e-08 |              -7.63e-08 |
|     2 |  91 |         1.23e-06 |             -1.16e-07 |               -4.85e-08 |          1.06e-06 |               1.06e-06 |
|     5 |  91 |        -1.15e-06 |              4.12e-06 |               -4.85e-08 |          2.92e-06 |               2.92e-06 |

August 2007 window cumulative net return: 1.76%
