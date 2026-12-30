# Asymmetric Reversals

Talk by Kent Daniel (Columbia). Paper: Baldi-Lanfranchi, Collin-Dufresne and Daniel, *Asymmetric Reversals*.

**Idea.** Strip market-wide, industry and earnings news out of each daily return. What is left is mostly
price pressure, which reverses. Forecast returns from the sign and age of those residual shocks.

```bash
export DSF_USER_AGENT="your-name your-email"     # the SEC asks for this
python -m sessions.asymmetric_reversals.run      # 2-3 minutes once data is cached; the first download takes far longer
```

Results: [`reports/asymmetric_reversals`](../../reports/asymmetric_reversals/README.md).

| File | Contents |
|---|---|
| `model.py` | Rank-standardised characteristics (eqs. 1-2), daily WLS decomposition (3-6), RES/SYS/RES±/IVOL/concentration (10-18), spline impulse responses (20-24), ASRES score (25-28) |
| `data.py` | Yahoo prices, S&P 500 members, earnings days from 8-K Item 2.02 acceptance times |
| `run.py` | Quintile sorts, Fama-MacBeth tests, impulse responses, factor returns with costs and FF6 alphas |

## Differences from the paper

| Paper | Here | Effect |
|---|---|---|
| All large-enough US stocks, 1972-2022 | Today's S&P 500 members, 2004-2026 | **Survivorship bias**, strongest for volatile stocks |
| 151 characteristics | 16 from prices and volume | Residuals keep some value, quality and investment variation |
| Market equity weights | 63-day median dollar volume | Tilts to heavily traded names |
| 49 industries | Sub-industries with 8+ members, otherwise sector | |
| Compustat announcement dates | 8-K Item 2.02 filing times | Filings cover the full period for most firms |
| Dense 1,008-coefficient regression | Spline version only (81 coefficients) | The paper finds the two agree |

Point-in-time index membership with delisted stocks is the change that would matter most. Supply it through
`data.load()`; nothing else needs to change.
