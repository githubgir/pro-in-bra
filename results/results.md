# Replication results (cost_scale = 0.1)

## Table 2 - Out-of-sample R2

|                   | With hindsight - Linear   | With hindsight - Nonlinear   | Without hindsight - Linear   | Without hindsight - Nonlinear   |
|:------------------|:--------------------------|:-----------------------------|:-----------------------------|:--------------------------------|
| Sparse factors    | 0.10%                     | 0.08%                        | 0.05%                        | 0.03%                           |
| Nonsparse factors | 0.22%                     | 0.34%                        | 0.13%                        | 0.19%                           |


## Table 3 - Mean monthly returns, long-short (%, NW t-stats, 4 lags)

**Standard (incl. microcaps, factor hindsight, no costs)**

|                        | Linear         | Nonlinear      | Nonlinear minus Linear   |
|:-----------------------|:---------------|:---------------|:-------------------------|
| Sparse                 | 1.43*** (4.16) | 1.26*** (3.63) | -0.18 (-1.24)            |
| Nonsparse              | 2.42*** (8.06) | 2.96*** (9.76) | 0.54*** (3.45)           |
| Nonsparse minus Sparse | 0.99*** (3.87) | 1.70*** (4.93) | 1.53*** (4.61)           |


**Intermediate (excl. microcaps, no hindsight, no costs)**

|                        | Linear         | Nonlinear      | Nonlinear minus Linear   |
|:-----------------------|:---------------|:---------------|:-------------------------|
| Sparse                 | 0.44 (1.30)    | 0.45 (1.22)    | 0.01 (0.07)              |
| Nonsparse              | 1.05*** (3.63) | 1.16*** (4.25) | 0.11 (0.76)              |
| Nonsparse minus Sparse | 0.61** (2.22)  | 0.71** (2.54)  | 0.72*** (3.27)           |


**Realistic (excl. microcaps, no hindsight, cost-aware, net of costs)**

|                        | Linear       | Nonlinear      | Nonlinear minus Linear   |
|:-----------------------|:-------------|:---------------|:-------------------------|
| Sparse                 | 0.05 (0.22)  | 0.00 (0.01)    | -0.05 (-0.44)            |
| Nonsparse              | 0.48* (1.66) | 0.58** (2.09)  | 0.10 (0.62)              |
| Nonsparse minus Sparse | 0.42* (1.81) | 0.57*** (2.77) | 0.52*** (2.76)           |


## Table 4 - Spanning-regression alphas, long-short (% per month)

**Standard (incl. microcaps, factor hindsight, no costs)**

|                                        | alpha (t)      |
|:---------------------------------------|:---------------|
| Nonsparse over sparse (linear)         | 1.80*** (6.31) |
| Nonsparse over sparse (nonlinear)      | 2.71*** (7.58) |
| Nonlinear over linear (sparse)         | -0.03 (-0.20)  |
| Nonlinear over linear (nonsparse)      | 1.14*** (5.88) |
| Nonlinear nonsparse over linear sparse | 2.65*** (6.94) |


**Intermediate (excl. microcaps, no hindsight, no costs)**

|                                        | alpha (t)      |
|:---------------------------------------|:---------------|
| Nonsparse over sparse (linear)         | 0.86*** (4.07) |
| Nonsparse over sparse (nonlinear)      | 0.96*** (4.89) |
| Nonlinear over linear (sparse)         | 0.02 (0.15)    |
| Nonlinear over linear (nonsparse)      | 0.26 (1.43)    |
| Nonlinear nonsparse over linear sparse | 0.92*** (5.32) |


**Realistic (excl. microcaps, no hindsight, cost-aware, net of costs)**

|                                        | alpha (t)      |
|:---------------------------------------|:---------------|
| Nonsparse over sparse (linear)         | 0.44* (1.95)   |
| Nonsparse over sparse (nonlinear)      | 0.57*** (3.07) |
| Nonlinear over linear (sparse)         | -0.05 (-0.54)  |
| Nonlinear over linear (nonsparse)      | 0.16 (0.92)    |
| Nonlinear nonsparse over linear sparse | 0.53*** (2.86) |


## Table 6 - Mean monthly returns, long-only minus EW market (%, NW t-stats, 4 lags)

**Standard (incl. microcaps, factor hindsight, no costs)**

|                        | Linear         | Nonlinear      | Nonlinear minus Linear   |
|:-----------------------|:---------------|:---------------|:-------------------------|
| Sparse                 | 0.57*** (4.48) | 0.32** (2.32)  | -0.26** (-2.38)          |
| Nonsparse              | 0.98*** (8.81) | 1.18*** (6.35) | 0.20 (1.22)              |
| Nonsparse minus Sparse | 0.41*** (3.31) | 0.86*** (3.52) | 0.60** (2.51)            |


**Intermediate (excl. microcaps, no hindsight, no costs)**

|                        | Linear         | Nonlinear      | Nonlinear minus Linear   |
|:-----------------------|:---------------|:---------------|:-------------------------|
| Sparse                 | 0.18 (1.32)    | 0.15 (0.89)    | -0.02 (-0.19)            |
| Nonsparse              | 0.38*** (3.34) | 0.40*** (4.41) | 0.02 (0.21)              |
| Nonsparse minus Sparse | 0.21* (1.73)   | 0.25 (1.40)    | 0.22 (1.63)              |


**Realistic (excl. microcaps, no hindsight, cost-aware, net of costs)**

|                        | Linear      | Nonlinear   | Nonlinear minus Linear   |
|:-----------------------|:------------|:------------|:-------------------------|
| Sparse                 | 0.00 (0.01) | 0.00 (0.04) | 0.00 (0.07)              |
| Nonsparse              | 0.11 (0.91) | 0.15 (1.60) | 0.04 (0.52)              |
| Nonsparse minus Sparse | 0.11 (0.99) | 0.14 (1.36) | 0.15 (1.55)              |


## Table 7 - Spanning-regression alphas, long-only minus EW market (% per month)

**Standard (incl. microcaps, factor hindsight, no costs)**

|                                        | alpha (t)      |
|:---------------------------------------|:---------------|
| Nonsparse over sparse (linear)         | 0.78*** (6.80) |
| Nonsparse over sparse (nonlinear)      | 1.29*** (5.88) |
| Nonlinear over linear (sparse)         | -0.05 (-0.52)  |
| Nonlinear over linear (nonsparse)      | 0.42** (2.20)  |
| Nonlinear nonsparse over linear sparse | 1.37*** (5.19) |


**Intermediate (excl. microcaps, no hindsight, no costs)**

|                                        | alpha (t)      |
|:---------------------------------------|:---------------|
| Nonsparse over sparse (linear)         | 0.32*** (3.48) |
| Nonsparse over sparse (nonlinear)      | 0.39*** (4.41) |
| Nonlinear over linear (sparse)         | 0.01 (0.05)    |
| Nonlinear over linear (nonsparse)      | 0.15** (2.03)  |
| Nonlinear nonsparse over linear sparse | 0.37*** (4.44) |


**Realistic (excl. microcaps, no hindsight, cost-aware, net of costs)**

|                                        | alpha (t)    |
|:---------------------------------------|:-------------|
| Nonsparse over sparse (linear)         | 0.11 (1.08)  |
| Nonsparse over sparse (nonlinear)      | 0.14* (1.78) |
| Nonlinear over linear (sparse)         | 0.00 (0.07)  |
| Nonlinear over linear (nonsparse)      | 0.08 (1.16)  |
| Nonlinear nonsparse over linear sparse | 0.15* (1.94) |


## Table 5 - Investability of long-short strategies

| info      | model     |   turnover_ignorant_% |   turnover_aware_% |   cost_ignorant_bp |   cost_aware_bp |   dtt95_ignorant |   dtt95_aware |
|:----------|:----------|----------------------:|-------------------:|-------------------:|----------------:|-----------------:|--------------:|
| sparse    | linear    |                  26.7 |               10.4 |               41.3 |            12.6 |              6.6 |           2.6 |
| sparse    | nonlinear |                  32.9 |               14.3 |               51.1 |            18.8 |              6.9 |           3.5 |
| nonsparse | linear    |                  69.3 |               44.4 |              103.3 |            57.4 |             10.6 |           8.9 |
| nonsparse | nonlinear |                  62.6 |               33.3 |               97.9 |            48   |             11   |           8.5 |


## Long-short performance summary

| setting      | info      | model     |   mean_% |   vol_% |   ann_sharpe |   t_nw |   max_dd_% |
|:-------------|:----------|:----------|---------:|--------:|-------------:|-------:|-----------:|
| standard     | sparse    | linear    |     1.43 |    6.18 |         0.8  |   4.16 |     -48.43 |
| standard     | sparse    | nonlinear |     1.26 |    6.08 |         0.72 |   3.63 |     -54.09 |
| standard     | nonsparse | linear    |     2.42 |    4.58 |         1.83 |   8.06 |     -35.83 |
| standard     | nonsparse | nonlinear |     2.96 |    4.29 |         2.39 |   9.76 |     -16.49 |
| intermediate | sparse    | linear    |     0.44 |    6.11 |         0.25 |   1.3  |     -67.43 |
| intermediate | sparse    | nonlinear |     0.45 |    6.52 |         0.24 |   1.22 |     -71.22 |
| intermediate | nonsparse | linear    |     1.05 |    5.09 |         0.72 |   3.63 |     -53.45 |
| intermediate | nonsparse | nonlinear |     1.16 |    5.05 |         0.8  |   4.25 |     -41.78 |
| realistic    | sparse    | linear    |     0.05 |    4.01 |         0.04 |   0.22 |     -63.45 |
| realistic    | sparse    | nonlinear |     0    |    4.98 |         0    |   0.01 |     -74.51 |
| realistic    | nonsparse | linear    |     0.48 |    4.58 |         0.36 |   1.66 |     -55.93 |
| realistic    | nonsparse | nonlinear |     0.58 |    4.94 |         0.4  |   2.09 |     -44.31 |

