# Haven't We Seen This Before? SeenIt on public news data

**The paper's return predictability does not carry over to these public news proxies.** With news counts since 1900, the slope of next-month returns on SeenItRet is -0.10 (t = -0.7); the paper reports 0.364 (t = 3.4) from 160 million articles. The two estimates are 2.6 standard errors apart. With Wall Street Journal topics the slope is -0.96 (t = -2.4): negative, the opposite of the paper's sign, on only 235 months.

The method is the same but the state spaces are not. The long one has 52 geopolitical themes instead of 162 economic ones, and the topical one covers 33 years instead of about 200. So this shows the result depends on the text archive; it does not refute the paper. Do not trade either version.

## Predicting next-month US market returns

|                                                      |   slope |      t |   effect_1sd |    R2 |   OOS R2 |   Clark-West t |   months |
|:-----------------------------------------------------|--------:|-------:|-------------:|------:|---------:|---------------:|---------:|
| News counts 1900+: SeenItRet                         |  -0.099 | -0.694 |       -0.001 | 0.000 |   -0.002 |         -0.647 |    1,288 |
| News counts 1900+: SeenItRet, 12m average            |  -0.057 | -0.233 |       -0.000 | 0.000 |   -0.002 |         -1.691 |    1,277 |
| News counts 1900+: Placebo (peers a year earlier)    |  -0.073 | -0.593 |       -0.001 | 0.000 |   -0.003 |         -0.453 |    1,288 |
| News counts 1900+: SeenItRisk, 12m average           |  -0.050 | -0.291 |       -0.001 | 0.000 |   -0.001 |         -0.139 |    1,277 |
| WSJ topics 1984-2017: SeenItRet                      |  -0.959 | -2.410 |       -0.008 | 0.028 |    0.028 |          1.842 |      235 |
| WSJ topics 1984-2017: SeenItRet, 12m average         |  -1.221 | -1.503 |       -0.006 | 0.017 |    0.007 |          1.091 |      224 |
| WSJ topics 1984-2017: Placebo (peers a year earlier) |  -0.530 | -1.521 |       -0.004 | 0.008 |    0.004 |          0.701 |      235 |
| WSJ topics 1984-2017: SeenItRisk, 12m average        |   0.193 |  0.256 |        0.001 | 0.001 |   -0.055 |         -0.784 |      224 |

Newey-West t-statistics, three lags. `effect_1sd` is the return change per one-standard-deviation signal move. Out-of-sample R² is against the expanding past mean; Clark-West above 1.645 is significant at 5%.

## Does familiarity help? (paper eq. 7)

|                      |   SeenItRet |     t |   x (1 - familiarity) |   t  |
|:---------------------|------------:|------:|----------------------:|-----:|
| News counts 1900+    |       -1.72 | -1.79 |                  2.63 | 1.62 |
| WSJ topics 1984-2017 |       -9.44 | -1.00 |                 11.66 | 0.92 |

The paper predicts a positive first slope and a negative interaction. Both proxies give the opposite signs.

![Slope of future monthly returns on smoothed SeenItRet, with 95% intervals](horizons.png)

## Predicting other outcomes with the same operator

|                                    |   slope |      t |   effect_1sd |    R2 |   OOS R2 |   Clark-West t |   months |   t given latest value |
|:-----------------------------------|--------:|-------:|-------------:|------:|---------:|---------------:|---------:|-----------------------:|
| News counts 1900+: inflation       |   0.183 |  2.046 |        0.000 | 0.007 |   -0.011 |          0.773 |    1,257 |                  2.583 |
| News counts 1900+: yield_change    |  -0.275 | -0.884 |       -0.007 | 0.001 |   -0.007 |         -0.196 |    1,257 |                 -1.321 |
| News counts 1900+: recession       |   0.191 |  1.626 |        0.029 | 0.005 |   -0.002 |          0.365 |    1,257 |                  0.557 |
| News counts 1900+: volatility      |  -0.246 | -4.164 |       -0.011 | 0.020 |    0.020 |          3.372 |      988 |                 -3.331 |
| WSJ topics 1984-2017: inflation    |   0.182 |  0.332 |        0.000 | 0.001 |   -0.020 |         -0.460 |      235 |                  0.035 |
| WSJ topics 1984-2017: yield_change |   0.304 |  1.055 |        0.015 | 0.005 |   -0.041 |         -0.974 |      235 |                  0.878 |
| WSJ topics 1984-2017: recession    |   0.931 |  2.683 |        0.110 | 0.122 |    0.163 |          1.732 |      235 |                  0.554 |
| WSJ topics 1984-2017: volatility   |   0.360 |  0.926 |        0.011 | 0.012 |   -0.029 |          0.487 |      235 |                  0.149 |

The paper finds these predictable too. The last column adds the outcome's latest value as a control: a small t-statistic there means similarity adds nothing beyond persistence. Only inflation survives with the expected sign, and not out of sample. Volatility is significant with the wrong sign.

## Allocation test: mean-variance equity weight, 0 to 1.5x, 5 bps costs

|                                        |   ann_return |   ann_vol |   sharpe |   t_stat_nw |   max_drawdown |   hit_rate |   skew |   n_periods |
|:---------------------------------------|-------------:|----------:|---------:|------------:|---------------:|-----------:|-------:|------------:|
| News counts 1900+: SeenIt timing       |        0.070 |     0.140 |    0.501 |       4.090 |         -0.662 |      0.584 | -0.807 |         969 |
| News counts 1900+: Past-mean timing    |        0.075 |     0.144 |    0.521 |       4.294 |         -0.667 |      0.589 | -0.786 |         969 |
| News counts 1900+: Buy and hold        |        0.080 |     0.149 |    0.534 |       4.622 |         -0.557 |      0.604 | -0.491 |         969 |
| WSJ topics 1984-2017: SeenIt timing    |        0.137 |     0.137 |    0.996 |       3.650 |         -0.186 |      0.635 | -0.411 |         104 |
| WSJ topics 1984-2017: Past-mean timing |        0.079 |     0.082 |    0.967 |       3.375 |         -0.107 |      0.673 |  0.178 |         104 |
| WSJ topics 1984-2017: Buy and hold     |        0.152 |     0.140 |    1.089 |       3.641 |         -0.177 |      0.683 | -0.278 |         104 |

Excess returns over T-bills. Risk aversion 4; five-year trailing variance.

![Cumulative excess return of the timing strategies](timing.png)

## Themes whose removal hurts most: News counts 1900+

|             |   R2 loss, basis points |
|:------------|------------------------:|
| country_ZAF |                    0.42 |
| country_ARG |                    0.42 |
| country_DEU |                    0.42 |
| country_NLD |                    0.42 |
| country_USA |                    0.41 |

With no overall predictability to explain, read these as noise.
