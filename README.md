# What drives the performance of ML factor strategies? A replication

A Python replication of **Esakia & Goltz (2025), "What Drives the Performance of Machine Learning
Factor Strategies?"** (Scientific Beta; [SSRN 5851562](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5851562)).

The paper splits the value added by ML return-prediction models into two parts:

* **Informational complexity**: a richer predictor set, either the 94 Gu-Kelly-Xiu characteristics
  ("nonsparse") or the Fama-French six-factor characteristics ("sparse").
* **Functional complexity**: a nonlinear model (a 32-16-8 neural network) instead of a linear one (ridge).

It evaluates the 2 × 2 grid in three increasingly realistic settings:

| Setting | Excludes microcaps | Removes factor hindsight | Trading costs |
|---|:-:|:-:|:-:|
| Standard | ✗ | ✗ | ✗ |
| Intermediate | ✓ (top 3000 by size) | ✓ (a characteristic enters the year after publication) | ✗ |
| Realistic | ✓ | ✓ | ✓ (cost-aware construction **and** net returns) |

## Headline: replication vs. paper (long-short, % per month, Newey-West t-stats with 4 lags)

| | Paper | Replication |
|---|---|---|
| **Standard**: sparse linear → nonsparse nonlinear | 1.45 → 3.63 | 1.43 → 2.96 |
| Standard: nonsparse − sparse (linear / nonlinear) | 1.19*** / 1.26*** | 0.99*** / 1.70*** |
| Standard: nonlinear − linear (sparse / nonsparse) | 0.91*** / 0.99*** | −0.18 / 0.54*** |
| **Intermediate**: sparse linear → nonsparse nonlinear | 0.33 → 1.45 | 0.44 → 1.16 |
| Intermediate: nonsparse − sparse (linear / nonlinear) | 0.73*** / 0.66** | 0.61** / 0.71** |
| Intermediate: nonlinear − linear (sparse / nonsparse) | 0.45 / 0.39* | 0.01 / 0.11 |
| **Realistic (net)**: sparse linear → nonsparse nonlinear | −0.07 → 0.79** | 0.05 → 0.58** |
| Realistic: nonsparse − sparse (linear / nonlinear) | 0.43* / 0.65*** | 0.42* / 0.57*** |
| Realistic: nonlinear − linear (sparse / nonsparse) | 0.21 / 0.43* | −0.05 / 0.10 |
| Long-only realistic, nonsparse nonlinear vs. EW market | 0.27** | 0.15 (t = 1.60) |
| OOS R² with hindsight, sparse lin / sparse NN / nonsparse lin / nonsparse NN | 0.06 / 0.19 / 0.20 / 0.40 % | 0.10 / 0.08 / 0.22 / 0.34 % |

**The paper's conclusions hold up:**

1. **The broader information set is the robust source of value.** It adds 0.4-0.7% per month in
   every setting and stays significant net of costs. The spanning alphas agree (Table 4).
2. **Nonlinearity mostly stops paying once microcaps and hindsight are removed.** It is
   insignificant in the intermediate and realistic settings. This replication finds even less value
   in nonlinearity than the paper, especially for the sparse model.
3. **Frictions shrink everything.** Returns fall from about 3% gross to about 0.5% net per month.
   Cost-aware construction cuts trading costs by roughly 45-70% relative to the cost-ignorant
   portfolios (Table 5).
4. **In long-only form, no complexity ingredient adds significant value in the realistic setting.**

### Feature importance (economic: lost long-short return in bp/month when a feature is muted; nonsparse models with hindsight)

| Feature | NN standard | NN intermediate | NN realistic | Ridge standard | Ridge realistic |
|---|---:|---:|---:|---:|---:|
| Short-term reversal (`mom1m`) | 35.7 | 8.0 | 6.8 | 21.5 | −5.1 |
| Illiquidity (`ill`) | 17.1 | 1.5 | −1.1 | 9.7 | 1.3 |
| Return volatility (`retvol`) | 14.7 | 0.2 | −3.2 | 8.2 | 0.3 |
| Share turnover (`turn`) | 15.3 | 9.7 | 8.9 | 22.1 | −1.9 |
| Turnover volatility (`std_turn`) | 18.5 | 3.6 | 4.9 | 18.7 | 5.0 |
| Momentum 12-1 (`mom12m`) | 9.3 | 14.8 | 13.5 | 11.8 | 2.8 |
| Momentum 6m (`mom6m`) | 7.8 | 9.1 | 9.5 | 14.7 | 4.4 |
| Market cap (`mvel1`) | −2.2 | 2.2 | 2.9 | 2.1 | 0.9 |

As in the paper, short-term reversal and liquidity-type signals dominate in the frictionless
setting but lose most of their value once microcaps are dropped and costs are charged. Momentum
and turnover-related characteristics keep their value. One difference: the paper finds market cap
worth 48 bp/month in the standard setting, while here it adds nothing. A likely cause is the
missing delisting returns, which matter most for microcaps. Full rankings, including the in-sample
R²-reduction measure, are in `results/feature_importance_{linear,nonlinear}.csv`.

Full tables are in [`results/results.md`](results/results.md) and as CSVs in `results/`.

![Cumulative long-short returns](results/cumulative_long_short.png)

## Method (what the code does)

| Step | Implementation | Paper reference |
|---|---|---|
| Data | Gu-Kelly-Xiu (2020) public characteristics file (94 characteristics, 1957-2021) | §2.1 |
| Preprocessing | Monthly cross-sectional rank scaled to [−1, 1]; missing values → 0 (median). Rows missing > 2/3 (nonsparse) or > 1/3 (sparse) of characteristics are dropped. Characteristics > 2/3 missing historically are dropped from training | §2.1 |
| Target | Next-month return minus the cross-sectional mean, pooled MSE | eq. (1)-(2) |
| Training | Expanding window from June 1963, refit every June; the last 12 years validate; out-of-sample July 1993-Nov 2021 | §2.2, Fig. 1 |
| Linear model | Ridge, penalty chosen on the validation block | §2.3 |
| Nonlinear model | MLP 32-16-8, ReLU, batch norm, Adam, L1 penalty on weights, batch 10k, ≤ 100 epochs, early-stopping patience 5, ensemble of random initialisations, random search over learning rate ∈ {1e-3, 1e-2} and L1 ∈ [1e-5, 1e-3] | Table A1 |
| Sparse set | beta, size, B/M, mom 12-1, operating profitability, asset growth. Without hindsight: FF3 before 1997, Carhart 1997-2014, FF5 + momentum from 2015 | §2.3, fn. 9 |
| Hindsight removal | A characteristic published in year P is used from the June P+1 refit (`mlfactor/characteristics.py`) | §2.4 |
| Portfolios | Equal-weighted top and bottom 10%, monthly rebalancing, weights drift between rebalances | §2.4 |
| Trading costs | Proportional half-spread; missing values imputed from the 20 nearest neighbours in (size, idiosyncratic vol, dollar volume) rank space | §2.6, eq. (3)-(4) |
| Cost-aware construction | Pairwise swap algorithm, eq. (5)-(8): `(sE_j − c_j)/N` vs. `sE_i/N + c_i(w_i − \|1/N − w_i\|)` | §2.7 |
| Statistics | NW(4) t-stats, spanning regressions, turnover, costs, 95th-percentile days-to-trade (US$1bn at Dec-2021, 10% of ADV) | Tables 3-7 |
| Feature importance | Statistical (in-sample R² drop) and economic (drop in out-of-sample strategy return when the feature is set to its median) | §3.4 |

## Deviations from the paper (read before comparing numbers)

1. **Returns.** CRSP is not public. Monthly returns are recovered from the GKX file itself as
   `RET(t) = mom1m(t+1)`, so **delisting returns are missing** (a delisted stock's last month is
   treated as 0%). The universe and market-cap ranks come from the GKX lagged market cap.
2. **Trading costs.** The paper uses Chung-Zhang (2014) closing quoted spreads from CRSP daily data.
   That estimator is implemented (`mlfactor.costs.chung_zhang_spread`), but the default run uses a
   proxy: half-spread = `0.10 × baspread`. GKX `baspread` is a daily high-low range measure, and the
   0.10 scale was chosen so that cost-ignorant trading costs land near the paper's Table 5 (41 vs.
   30 bp for sparse linear, 103 vs. 115 bp for nonsparse linear). Because the proxy has no
   decimalisation-era decline in spreads, it likely **overstates costs after 2001**. Rerun with
   `--cost-scale` to test sensitivity.
3. **Neural-network budget.** The runs were CPU-only, so the default is `NNConfig.fast()`: 4
   random-search trials × 1 initialisation, re-tuned every 3 years, with a 5-network ensemble.
   Table A1 calls for 20 trials × 3 initialisations, yearly tuning and a 10-network ensemble.
   `python scripts/02_train.py --paper` runs the full budget (about 10× the compute). The smaller
   budget is the most likely reason the sparse network does not beat ridge here (OOS R² 0.08% vs.
   the paper's 0.19%). Single networks are unstable out of sample, and larger ensembles help.
4. **Turnover definition.** Turnover is reported as one-way, `0.5 × Σ|Δw|` per leg, averaged
   over the two legs. The paper does not state its convention, so the levels are not directly
   comparable; the cost-ignorant vs. cost-aware reductions are.
5. **Sample.** Out-of-sample runs from July 1993 to Nov 2021 (the paper: June 1993 to Dec 2021).

## Running it

```bash
pip install -r requirements.txt
python scripts/01_build_panel.py        # downloads the GKX file (1.5 GB) to ../data, builds cache/panel.parquet (~2 min)
python scripts/02_train.py              # 8 models; checkpointed per refit year (resumable). ~1.5 h on 4 CPUs
                                        # run specs in parallel: python scripts/02_train.py nonsparse_nonlinear_hind ...
python scripts/03_backtest.py           # Tables 2-7, summary, chart -> results/ (~2 min)
python scripts/04_feature_importance.py # Figures 4-6 equivalents -> results/feature_importance_*.csv
pytest -q                               # unit tests (swap algorithm, cost imputation, ranking, ridge, publication schedule)
```

Set `MLFACTOR_DATA` / `MLFACTOR_CACHE` to move the data and cache folders. Peak memory is about
3-4 GB per training process.

## Layout

```
mlfactor/
  config.py           settings (Table A1 hyper-parameters, universe, cost scale, ...)
  characteristics.py  94 GKX characteristics, publication years, sparse/nonsparse sets by date
  data.py             panel: returns from mom1m, relative-return target, ranks, investable flag
  costs.py            Chung-Zhang spread estimator, kNN imputation, cost proxy
  models.py           ridge (chunked moments) and the PyTorch MLP ensemble with random search
  training.py         expanding-window annual refits, per-year checkpoints
  portfolios.py       cost-ignorant and cost-aware long-short / long-only back-tests
  analytics.py        Newey-West means, spanning regressions, table builders
scripts/              01 build panel -> 02 train -> 03 back-test -> 04 feature importance
results/              tables (CSV + markdown), monthly strategy returns, chart
```
