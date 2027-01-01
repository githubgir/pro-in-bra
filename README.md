# CorrFlow

Conditional generation of financial correlation matrices, implementing the method in
[From CorrGAN to CorrFlow](https://www.marti.ai/ml/2026/11/25/from-corrgan-to-corrflow.html)
(Gautier Marti, 2026).

1. **Coordinates.** Each correlation matrix R becomes the off-diagonal of log R, the generalized
   Fisher transform. Any real coordinates map back to a positive-definite matrix with unit
   diagonal, so samples are never repaired (`gft.py`).
2. **Network.** Assets are nodes and coordinates are edges, with symmetric pooling and one shared
   edge rule. Relabelling assets relabels the output (`model.py`).
3. **Flow matching.** The network regresses the velocity from Gaussian noise to data, given a market
   regime and a performance score. Sampling takes 25 Heun steps (`flow.py`).

## Use

```bash
pip install -e ".[benchmark,dev]"
pytest
```

```python
from corrflow import CorrFlow, TrainConfig, rolling_correlations

data = rolling_correlations(returns, window=252, stride=5)   # returns: dates x assets
train = data.between(last="2020-12-31")

model = CorrFlow(TrainConfig(epochs=60))
model.fit(train)
stressed = model.sample(regime=0, n=1000, seed=0)            # 0 stressed, 1 normal, 2 rally
bad_year = model.sample(regime=0, score=-1.5, n=1000)        # score: annualised Sharpe ratio
```

Generated rows are anonymous: the model learns the distribution of matrices up to relabelling, so
row 3 of a sample is not your third asset.

## Benchmark

`python scripts/benchmark.py` uses the 20 S&P 500 stocks bundled with skfolio. It trains on
1990-2011 and tests on 2015-2022, and no return is shared between the two. The epoch count (20, 60 or
200) was chosen on 2012-2014. `--prices file.csv` runs it on your own universe. Five seeds,
mean ± std:

| Test period | Valid | Sliced Wasserstein (lower is better) | Coverage (higher) | Classifier AUC (0.5 is ideal) |
|---|---|---|---|---|
| CorrFlow | 100% | 0.749 ± 0.019 | 0.527 ± 0.073 | 0.994 ± 0.002 |
| Historical replay | 100% | 0.680 ± 0.018 | 0.223 ± 0.105 | 0.975 ± 0.007 |
| Gaussian in GFT coordinates | 100% | 0.694 ± 0.024 | 0.726 ± 0.101 | 0.985 ± 0.003 |

**CorrFlow does not beat the simple baselines on distance here.** It covers more of the test period
than replay, but less than a Gaussian fitted in the same coordinates. The post reports the opposite
ordering against replay (0.712 vs 0.886) on 80 Taiwanese stocks. That is a different dataset and a
different set of 21 summaries, so the numbers are not comparable.

- The market changed: smallest eigenvalues in 2015-2022 are far below those of the training period,
  and every method misses this.
- In-sample, where the market cannot have changed, CorrFlow's distance is 0.191 (two seeds) against
  0.119 for the Gaussian. It tracks the market mode, smallest eigenvalue and hierarchy closely, but
  the spread of correlations across pairs is too low.
- The data is small: 1,059 training windows overlap heavily (about 22 non-overlapping years), and only
  38 are stressed. The test period has no stressed windows, so **stressed samples are untested**.

![Summary distributions](results/summaries.png)
![Example matrices](results/matrices.png)

`--evaluate-on train` scores the in-sample fit. In that mode the AUC can fall below 0.5, a side effect
of splitting folds by time. The full five-seed run takes about 15 minutes on four CPU cores.

## Choices the post leaves open

The post is an overview and does not give these, so they are this implementation's own and may
differ from the paper and the author's code:

- network width, depth, pooling (mean and std) and conditioning (FiLM); optimiser settings
- regimes: Sharpe ratio of the equal-weight portfolio in the window, below -0.5 stressed, above 2
  rally; the score is that Sharpe ratio
- the 21 summaries, their scaling by the training period, and the coverage and classifier definitions

Not implemented: the cCorrGAN and image-diffusion baselines, and the Taiwan dataset.
`sample(n_assets=...)` accepts other sizes, but the post finds that transfer across sizes is unreliable.
