# LLM-guided hypothesis discovery: a signal laboratory on public data

**In this search, no single signal clears the bar that luck sets.** The random-grammar search found 75 signals with |t| above 1.96 out of 280. The same search on returns shuffled across firms finds 30 on average, and its best one exceeds |t| = 4.5 in one run out of twenty, so that is the hurdle a search of this size has to beat. Across 20 random-grammar searches with different seeds, the best signal cleared it in 5, where luck alone would give about 1: some signal is there, but which formula a single search crowns is unreliable.

**As a group they carry some information.** Formulas were chosen on 2010-2018 data only. In 2018-2026, 91% kept their sign, 51% were significant again, and their average had a Sharpe ratio of 1.09 before costs (discovery: 1.70). Part of that is likely survivorship: the universe is today's index members, and a bias that favours the same kind of firm in both periods also passes a holdout test.

**No language model was used here.** No API credentials were available, so formulas came from a random grammar that mutates its best earlier ones. This is the baseline a language model has to beat, not a test of the paper's agent. Run with `--claude` for the real thing.

## How many signals survive each filter

|                                |   signals |   distinct |   same sign in holdout |   holdout |t| > 1.96, same sign |
|:-------------------------------|----------:|-----------:|-----------------------:|--------------------------------:|
| All tested                     |       280 |        198 |                   0.71 |                            0.19 |
| |t| > 1.96                     |        75 |         50 |                   0.91 |                            0.51 |
| |t| > 3                        |        17 |         14 |                   1.00 |                            0.71 |
| BHY, 5%                        |         0 |          0 |                        |                                 |
| Holm, 5%                       |         0 |          0 |                        |                                 |
| Bonferroni, 5%                 |         0 |          0 |                        |                                 |
| Bayesian p < 5%                |        19 |         15 |                   1.00 |                            0.74 |
| Above 95% of shuffled searches |         0 |          0 |                        |                                 |

'Distinct' counts signals whose correlation with every stronger one is below 0.7. The paper tests 280 candidates on about 60 years of data for all US stocks: 159 significant, 38 distinct, and 6 to 9 left after the strictest filters.

![Discovery t-statistic of every signal against its holdout t-statistic](holdout.png)

## The ten strongest distinct signals

|                                                                                           |     t |   t with known signals |   FF6 alpha t |   holdout t |   closest known |   correlation |
|:------------------------------------------------------------------------------------------|------:|-----------------------:|--------------:|------------:|----------------:|--------------:|
| `mul(div(assets, inventory), div(assets, net_income))`                                    | -3.63 |                  -2.11 |         -2.96 |       -3.33 |   profitability |         -0.33 |
| `mul(div(dividends, revenue), div(debt, stock_comp))`                                     | -3.52 |                  -2.40 |         -4.14 |       -2.26 |          payout |          0.35 |
| `mul(div(dividends, cfo), div(equity, stock_comp))`                                       | -3.48 |                  -2.26 |         -4.53 |       -2.12 |           value |          0.39 |
| `max(rank(div(assets, net_income)), rank(div(equity, rnd)))`                              | -3.42 |                  -2.74 |         -3.92 |       -2.46 |           value |          0.54 |
| `sub(vol3(div(delta(market_cap), lag(cfo))), rank(div(net_income, cfo)))`                 |  3.41 |                   1.90 |          2.32 |        0.41 |          payout |         -0.29 |
| `sub(rank(div(acquisitions, current_assets)), rank(div(sub(stock_comp, buybacks), ppe)))` | -3.39 |                  -3.49 |         -2.82 |       -2.01 |          payout |          0.41 |
| `mul(div(market_cap, equity), div(debt, stock_comp))`                                     | -3.30 |                  -2.43 |         -3.13 |       -2.86 |            size |          0.17 |
| `sub(indrank(div(equity, net_income)), indrank(div(revenue, assets)))`                    | -3.28 |                  -1.71 |         -3.74 |       -2.68 |   profitability |         -0.46 |
| `div(rank(div(cfo, net_income)), rank(div(dividends, stock_comp)))`                       |  3.21 |                   3.07 |          2.79 |        2.33 |   profitability |         -0.05 |
| `sub(rank(div(acquisitions, current_assets)), rank(div(sub(assets, buybacks), ppe)))`     | -3.19 |                  -3.34 |         -3.08 |       -1.54 |             R&D |         -0.17 |

'With known signals' adds size, value, profitability, asset growth, accruals, R&D, payout and momentum to the regression.

## Did the search learn?

| generation   |   hit_rate |   mean_abs_t |   holdout_hit_rate |
|:-------------|-----------:|-------------:|-------------------:|
| 1            |       0.12 |         0.96 |               0.17 |
| 2            |       0.25 |         1.20 |               0.15 |
| 3            |       0.17 |         1.20 |               0.12 |
| 4            |       0.23 |         1.32 |               0.15 |
| 5            |       0.33 |         1.39 |               0.23 |
| 6            |       0.38 |         1.62 |               0.30 |
| 7            |       0.40 |         1.56 |               0.17 |

Hit rate is |t| above 1.96 in the discovery sample. The paper's agent rises from 44% to 78% over seven generations. A rising rate alone shows the search fits the discovery data; the holdout column shows whether that carried over.

## The same search on shuffled returns

|      |   share above 1.96 |   largest |t| |
|:-----|-------------------:|--------------:|
| mean |               0.11 |          3.51 |
| 50%  |               0.11 |          3.50 |
| max  |               0.16 |          5.04 |

50 full searches.

## How much one search depends on its seed

|      |   |t| > 1.96 |   largest |t| |   same sign in holdout |   holdout |t| > 1.96, same sign |   holdout Sharpe |
|:-----|-------------:|--------------:|-----------------------:|--------------------------------:|-----------------:|
| mean |        64.00 |          4.18 |                   0.89 |                            0.39 |             1.10 |
| min  |        41.00 |          3.56 |                   0.76 |                            0.20 |             0.90 |
| 50%  |        64.50 |          4.15 |                   0.90 |                            0.38 |             1.07 |
| max  |        79.00 |          5.50 |                   0.96 |                            0.53 |             1.33 |

20 random-grammar searches on the real returns. The tables above show the first of them.

## Portfolio of the distinct signals, weighted by discovery sign

|           |   ann_return |   ann_vol |   sharpe |   t_stat_nw |   max_drawdown |   hit_rate |   skew |   n_periods |
|:----------|-------------:|----------:|---------:|------------:|---------------:|-----------:|-------:|------------:|
| discovery |         0.08 |      0.05 |     1.70 |        4.60 |          -0.05 |       0.75 |   0.04 |          96 |
| holdout   |         0.08 |      0.08 |     1.09 |        2.98 |          -0.12 |       0.63 |   0.13 |         100 |

Equal weight across distinct signals with |t| above 1.96, before costs, per unit of a rank-weighted long-short portfolio.

The paper highlights leverage times growth in property, plant and equipment. On this sample its t-statistic is -1.2 in the discovery years and -0.4 in the holdout.
