# Optimized agentic AI for asset pricing: the earnings-announcement benchmark

**Transcript text adds 5.3 points to the 7.0% that the surprise explains, even without a language model.** Across 10,738 calls by S&P 500 members, 2018 to October 2024, the earnings surprise explains 7.0% of the variation in announcement-day return ranks. Adding a regression on transcript words, retrained each January on earlier years only, raises that to 12.4%. There is no sign of a tradable edge afterwards: the 20-day drift after the event is insignificant for every predictor (largest |t| 1.5). The paper reports 5.0% for surprise alone and 14.3% with Claude Opus 4.5, on 1,849 firms of all sizes in one quarter, so the levels are not directly comparable.

**The Claude, GEPA and ACE predictors were not run for this report**, because no API credentials were available. They are implemented and tested against a scripted model; run with `--llm` to add them.

## Share of announcement-return variation explained (R²)

|                                    |   alone |   with control |   low |   high |   gain |   gain low |   gain high |   events |
|:-----------------------------------|--------:|---------------:|------:|-------:|-------:|-----------:|------------:|---------:|
| Earnings surprise                  |   0.070 |          0.070 | 0.059 |  0.082 |  0.000 |      0.000 |       0.000 |   10,738 |
| Word-list tone                     |   0.014 |          0.081 | 0.069 |  0.093 |  0.010 |      0.006 |       0.015 |   10,738 |
| Ridge on transcript words          |   0.052 |          0.105 | 0.091 |  0.120 |  0.035 |      0.026 |       0.043 |   10,738 |
| Ridge, plus change since last call |   0.078 |          0.124 | 0.108 |  0.140 |  0.053 |      0.042 |       0.064 |   10,738 |

Percentile ranks within quarter. 99% bootstrap intervals, paired across rows. 'Gain' is the increase over the surprise alone.

![R-squared by quarter for the surprise alone and with transcript words](by_quarter.png)

## Early and late reporters: R² with the surprise included (paper Table 5)

|                                    |   early |   late |
|:-----------------------------------|--------:|-------:|
| Earnings surprise                  |   0.077 |  0.064 |
| Word-list tone                     |   0.089 |  0.072 |
| Ridge on transcript words          |   0.115 |  0.094 |
| Ridge, plus change since last call |   0.134 |  0.114 |

## Can it be traded after the event?

|                                    |   bottom fifth, % |   top fifth, % |   spread, % |     t |   quarters |
|:-----------------------------------|------------------:|---------------:|------------:|------:|-----------:|
| Earnings surprise                  |              0.38 |           0.82 |        0.44 |  1.46 |         26 |
| Word-list tone                     |              0.59 |           0.59 |       -0.00 | -0.00 |         26 |
| Ridge on transcript words          |              0.30 |           0.54 |        0.23 |  0.80 |         26 |
| Ridge, plus change since last call |              0.19 |           0.35 |        0.16 |  0.56 |         26 |

Predictions need the transcript, so they explain the announcement-day move rather than forecast it. This table asks what is left: market-adjusted return over the 20 trading days that start one close after the event day.
