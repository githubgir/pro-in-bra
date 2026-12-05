# Statistical Arbitrage with PCA and Factor-Residual Mean Reversion

A reference Python implementation of the **Avellaneda & Lee (2010)** PCA statistical-arbitrage framework,
with the extensions described in Simone Menaldo's article *"Statistical Arbitrage with PCA and Factor-Residual
Mean Reversion"*. The article itself was not accessible (Medium returned 403), so this build follows the
published paper and the article's outline.

| Article section | Implementation |
|---|---|
| PCA eigenportfolios, Random Matrix Theory | `statarb/pca.py`: dollar-denominated eigenportfolios `Q = v / sigma`, factor count from the Marchenko–Pastur edge `(1+sqrt(N/T))^2` (or fixed K / variance target), eigenvector sign and order alignment |
| OU modelling and s-scores | `statarb/ou.py`: 60-day factor regression, cumulative residual `X`, AR(1) to OU mapping, Kendall short-sample bias correction, `kappa > 252/30` filter, centred s-score, drift-adjusted s-score |
| Entry/exit, portfolio construction | `statarb/signals.py`: asymmetric state machine (open at ±1.25, close long at −0.50, close short at +0.75, optional time stop). `statarb/portfolio.py`: closed-form `w = w0 − D C (C'DC)^{-1} C'w0`, factor- and dollar-neutral under `Sigma = BFB' + D` |
| Execution realities | `statarb/backtest.py`: next-close fill (removes close-to-close bid-ask bounce), half-spread, square-root impact on ADV, borrow fee on shorts |
| Profit decomposition | `statarb/analytics.py`: Lo–MacKinlay (1990) `E[pi] = C − O − sigma^2(mu)` (cross-serial, own-autocovariance, mean dispersion), plus performance stats |

## Usage

```bash
pip install -r requirements.txt
python -m pytest tests                      # 10 tests: synthetic planted-factor / OU data
python scripts/run_backtest.py --start 2005-01-01 --end 2025-12-01 --out reports
```

```python
from statarb import Config, run_backtest
from statarb.data import load_yahoo
px, vol = load_yahoo(start="2005-01-01")
res = run_backtest(px, vol, Config(factor_method="mp", exec_lag=1))
res.returns[["gross", "net"]]
```

## Results (94 US large caps, 2006–2025): see [`reports/report.md`](reports/report.md)

| Variant | Sharpe gross | Sharpe net |
|---|---|---|
| Baseline (MP factors, next-close fill, costs) | 0.43 | −0.41 |
| Fixed K = 15 (paper) | 0.36 | −1.02 |
| No AR(1) bias correction | 0.67 | 0.00 |
| Frictionless | 0.43 | 0.43 |

What the backtest shows:
* **The gross edge exists but is thin.** It is about 1.8%/yr at 0.7x gross leverage. Costs (spread 2.0%, impact
  1.3%, borrow 0.2%/yr) more than consume it. This matches the article's point that "gross edges are
  measured in basis points", and the decay of the strategy reported after 2003.
* **Turnover is the killer.** Daily turnover is about 32% of equity. Much of it is hedge churn: the betas are
  re-estimated every day, so the neutral weights move even when the signal states do not.
* **The MP-selected factor count (median 4, range 2–6) beats the paper's fixed K = 15** on a 94-name universe.
  With N/T ≈ 0.37, most of 15 eigenvectors are noise.
* **Lo–MacKinlay at lag 1:** own-autocovariance reversal is positive, but it is almost exactly cancelled by
  negative cross-serial (lead-lag) covariance. This is why factor-residual reversal, not raw-return reversal, is
  the thing to trade.

Caveats: the universe is a fixed list of today's large caps, so it is survivorship-biased. Large caps are the
least favourable universe for residual reversion: Avellaneda–Lee used about 1,000 names. Yahoo adjusted closes
stand in for executable prices.

Natural next steps: a no-trade band on hedge rebalancing, ETF sector factors (the paper's alternative to PCA),
a broader liquid universe with point-in-time membership, volume-time ("trading time") returns, and
regime-dependent thresholds.

## References
* Avellaneda, M. & Lee, J.-H. (2010). Statistical arbitrage in the U.S. equities market. *Quantitative Finance* 10(7).
* Lo, A. & MacKinlay, A. C. (1990). When are contrarian profits due to stock market overreaction? *RFS* 3(2).
* Khandani, A. & Lo, A. (2007). What happened to the quants in August 2007?
* Laloux, L., Cizeau, P., Bouchaud, J.-P. & Potters, M. (1999). Noise dressing of financial correlation matrices. *PRL* 83.
