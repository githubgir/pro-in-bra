# Asymmetric Reversals: signed residual returns in S&P 500 stocks

**The monthly asymmetry does not replicate in large caps, and most of what ASRES earns comes from its older lags.** From December 2007, ASRES earns 0.56% a month before costs (t = 2.3, Sharpe 0.50), against 0.28% for plain residual reversal and -0.09% for raw reversal. The paper reports 0.60% for ASRES after 2001 and a full-sample Sharpe ratio of 2.55. Two cautions: scoring only the first 21 lags, the reversal part, earns 0.25%, no better than plain residual reversal, and the return since 2016 is not significant (t = 1.4).

The paper's central claim is that positive residuals reverse more than negative ones over a month, which explains why volatile stocks underperform. Here the slope is 0.016 on positive residuals and -0.039 on negative ones, the reverse ordering (difference t = 2.7), and volatile stocks *outperform* (0.22, t = 2.0). Survivorship is the likely cause: a volatile stock that is in today's index is one whose large moves ended well. What does match is the mechanical link between volatility and signed residuals (0.072 and -0.069; paper 0.078 and -0.067).

**Treat this as a test of the method, not a tradable backtest.** The universe is today's 503 index members traced back, so every stock survived. Accounting characteristics are not included: the decomposition uses 16 price and volume characteristics plus industries instead of 151, and explains 37% of weighted cross-sectional variance on an average day.

## Quintile sorts: next-month return, % (paper Table 1)

|                     |   Q1 |   Q2 |   Q3 |   Q4 |   Q5 |   High-low |     t |
|:--------------------|-----:|-----:|-----:|-----:|-----:|-----------:|------:|
| RES: value-weighted | 1.49 | 1.21 | 1.26 | 1.21 | 1.42 |      -0.07 | -0.29 |
| RES: equal-weighted | 1.70 | 1.39 | 1.22 | 1.20 | 1.38 |      -0.33 | -2.51 |
| SYS: value-weighted | 1.08 | 1.33 | 1.09 | 1.42 | 1.39 |       0.31 |  0.89 |
| SYS: equal-weighted | 1.22 | 1.23 | 1.34 | 1.50 | 1.60 |       0.38 |  1.54 |
| RET: value-weighted | 1.25 | 1.15 | 1.36 | 1.06 | 1.53 |       0.28 |  0.87 |
| RET: equal-weighted | 1.43 | 1.35 | 1.27 | 1.28 | 1.56 |       0.13 |  0.60 |

The paper finds residual returns (RES) reverse, t = -8.5, and systematic returns (SYS) continue, t = 5.4.

## Does the reversal explain idiosyncratic volatility? (paper Table 2)

|                   |   IVOL |   t(IVOL) |   RES+ |   t(RES+) |   RES- |   t(RES-) |   CONC+ |   t(CONC+) |   CONC- |   t(CONC-) |
|:------------------|-------:|----------:|-------:|----------:|-------:|----------:|--------:|-----------:|--------:|-----------:|
| (1) IVOL          |  0.215 |     2.028 |        |           |        |           |         |            |         |            |
| (2) RES+          |        |           |  0.027 |     1.906 |        |           |         |            |         |            |
| (3) RES-          |        |           |        |           | -0.044 |    -2.950 |         |            |         |            |
| (4) Both          |        |           |  0.016 |     1.215 | -0.039 |    -2.731 |         |            |         |            |
| (5) IVOL, RES+    |  0.236 |     2.107 |  0.005 |     0.358 |        |           |         |            |         |            |
| (6) IVOL, RES-    | -0.006 |    -0.060 |        |           | -0.043 |    -3.015 |         |            |         |            |
| (7) All           | -0.102 |    -1.192 |  0.022 |     1.550 | -0.045 |    -3.310 |         |            |         |            |
| (8) Concentration |        |           |  0.016 |     1.162 | -0.040 |    -2.759 |  -0.004 |     -0.900 |   0.002 |      0.535 |

Monthly Fama-MacBeth, weighted, with beta, size proxy and momentum controls. Paper: IVOL alone -0.195 (t = -5.3); together RES+ -0.063 (-12.4) and RES- -0.035 (-4.3); with all three IVOL is 0.050 (1.3).

## What IVOL is made of (paper eq. 15)

|       |   coef |    tstat |
|:------|-------:|---------:|
| const |  0.001 |    9.410 |
| RES+  |  0.072 |  107.614 |
| RES-  | -0.069 | -128.658 |

Paper slopes: 0.078 on RES+, -0.067 on RES-.

![Response of returns to signed daily shocks, with 95 percent bands](impulse.png)

## Reversal of a 1% residual shock, basis points

|                |   day 1 |   day 5 |   day 21 |   day 63 |   day 126 |   day 252 |
|:---------------|--------:|--------:|---------:|---------:|----------:|----------:|
| positive shock |     3.0 |     5.2 |      7.0 |      4.7 |       4.1 |      -2.4 |
| negative shock |     1.0 |     3.6 |      6.8 |      8.5 |      10.1 |       5.7 |

Distance back from the initial 100 bp move. The paper finds negative shocks reverse faster and positive ones for longer; neither shows clearly here.

## Reversal factors: long-short quintiles, before costs (paper Table 7)

|                      |   mean, % a month |     t |   volatility, % |   Sharpe |   FF6 alpha, % a month |   alpha t |   paper mean |   paper Sharpe |
|:---------------------|------------------:|------:|----------------:|---------:|-----------------------:|----------:|-------------:|---------------:|
| STREV                |             -0.09 | -0.33 |           15.42 |    -0.07 |                  -0.26 |     -0.88 |         0.26 |           0.22 |
| RES                  |              0.28 |  1.99 |            7.57 |     0.45 |                   0.14 |      1.05 |         1.07 |           2.12 |
| ASRES                |              0.56 |  2.33 |           13.54 |     0.50 |                   0.48 |      1.94 |         1.18 |           2.55 |
| ASRES, first 21 lags |              0.25 |  1.16 |           11.16 |     0.27 |                   0.25 |      1.14 |              |                |

All use the same stocks and months. 'First 21 lags' drops the longer lags, which leaves out residual momentum. Paper figures cover all large-enough US stocks, 1974 to 2022.

![Cumulative long-short return of the reversal factors before costs](factors.png)

## Can it be traded?

|                      |   turnover, x a month |   break-even cost, bp |   Sharpe at 2 bp |   Sharpe at 5 bp |   Sharpe at 10 bp |
|:---------------------|----------------------:|----------------------:|-----------------:|-----------------:|------------------:|
| STREV                |                  3.21 |                 -2.75 |            -0.12 |            -0.19 |             -0.32 |
| RES                  |                  3.22 |                  8.75 |             0.34 |             0.19 |             -0.06 |
| ASRES                |                  2.87 |                 19.58 |             0.45 |             0.37 |              0.24 |
| ASRES, first 21 lags |                  3.15 |                  7.91 |             0.20 |             0.10 |             -0.07 |

Costs are per dollar traded, one way. Turnover counts both legs.

## By period

|         |   STREV, % a month |   STREV t |   RES, % a month |   RES t |   ASRES, % a month |   ASRES t |   ASRES, first 21 lags, % a month |   ASRES, first 21 lags t |
|:--------|-------------------:|----------:|-----------------:|--------:|-------------------:|----------:|----------------------------------:|-------------------------:|
| to 2015 |              -0.08 |     -0.20 |             0.48 |    2.46 |               0.71 |      2.08 |                              0.30 |                     0.73 |
| 2016 on |              -0.09 |     -0.25 |             0.14 |    0.70 |               0.45 |      1.36 |                              0.21 |                     1.02 |
