# Methodology

## 1. Timeline

| Symbol | Meaning |
|---|---|
| R | ranking snapshot, when it is public (Russell-style indices) |
| A | last close before the announcement is known. Notices come after the close, so A+1 is the first reaction day |
| E | close at which index funds trade: the last close *before* the effective date |

| Window | Days | Reading |
|---|---|---|
| Run-in | A-19 to A | anticipation **plus selection**, never read as impact |
| Announcement | A+1 | earned only by those already positioned |
| Drift | A+2 to E | open to anyone who reads the news |
| Run-up | A+1 to E | total move the index funds pay |
| Reversal | E+1 to E+20 | the temporary part, a transfer to liquidity providers |

The A-to-E gap varies, so windows are anchored on both dates instead of using fixed lengths.

## 2. Demand

`Q_i = sum over indices of AUM_k * (w_after - w_before)`, using AUM known at A.

* **Net across indices that trade on the same date.** A stock moving from large to small cap is sold by one group and
  bought by another. Such stocks form separate "migration" groups.
* **Restate at A prices.** Trade-date weights contain the price move being studied. The share count is what is known in advance.
* `active_follow` lets a share of benchmarked active AUM trade as well (default 0).
* Demand pressure is `x = sign(Q) * sigma * sqrt(|Q| / ADV)`. Volatility and ADV use data up to A-21, before event volume.

## 3. Abnormal returns

Raw, market-adjusted and style-adjusted returns are all reported. The style benchmark is:

* **With exposures:** a daily cross-sectional regression, weighted by the square root of market cap. Index members are reweighted on
  the same dates, so they are contaminated controls. `x` therefore enters as an extra regressor but is *not* removed from the residual.
  Additions and deletions are left out of the fit before the announcement.
* **Without exposures:** betas to tradable factors over 250 days ending at A-21, shrunk towards a market beta of 1. No alpha
  is carried forward, because additions are past winners and their alpha would bias event returns down.

A placebo repeats the run-up window 40 days earlier. It shows how much selection each benchmark leaves behind.

## 4. Inference

Stocks in one reconstitution share a date, so **the date is the unit of information**. Three methods are reported: errors clustered
by date, the Boehmer-Musumeci-Poulsen test with the Kolari-Pynnonen correction, and a bootstrap over dates. Regressions use
leave-one-date-out (CR3) errors, because a few large dates dominate. With 8 annual events, treat every t-statistic as rough.

## 5. Demand curve

* `CAR = k*x`, weighted by `1/sigma^2`, with date fixed effects when dates have many names.
* Adding `sign(Q)` tests whether the *size* of demand matters beyond being added or deleted.
* Momentum and size controls are a robustness check only. They nearly identify additions against deletions and absorb the effect.
* Also reported: price move per 1% of market cap, the size exponent, and the share of the run-up that reverses.

## 6. Arbitrageurs

| Strategy | Entry | Exit |
|---|---|---|
| Anticipate | from R, on predicted changes | E, or A+1 if the prediction was wrong |
| Trade the news | from the A+1 close, over up to 3 days | E, selling to index funds |
| Fade at the close | E, opposite the flow | over the 3 days to E+20 |

* **Signal:** `k*|x|`, with `k` estimated only from events that closed before entry and shrunk by `1 - 1/t^2`.
* **Sizing:** maximises expected return less costs less idiosyncratic risk, name by name since factor risk is hedged. Capped by
  volume, name and gross exposure.
* **Costs:** spread, square-root impact, stock borrow, hedge trading. Closing-auction liquidity is ADV plus the passive flow.
* **Capacity:** the backtest is rerun over fund sizes. It charges own impact but does not model crowding.

## 7. Passive funds

The benchmark trades at the same distorted price, so the cost is invisible in tracking difference. Two measures:

* **Against the A price:** `Q * (1 - 1/(1+CAR))` over the run-up. An upper bound, because some of the move may be information.
* **Later reversed:** `-Q * CAR` after E. The clean transfer, but noisy.

House transaction costs are **not** added to these, because the closing price already contains the impact of the flow. They are charged
in the execution study, where one fund trades away from the close and trades its saving against tracking error.

Passive cost and hedge-fund profit are linked, not equal: the index effect is paid to everyone who sold to the funds, including
holders who did nothing. A backtest bounds what one arbitrageur captures.

## 8. Validation

`python -m indexrecon montecarlo` simulates 40 markets with known impact (`results/montecarlo.csv`). With the style benchmark:

* Run-up and reversal intervals for additions and deletions cover the truth 95% of the time. Additions' run-up is understated by about
  0.2 points on a true 2.4%, and deletions' reversal is overstated by about 0.3 points on 1.7%.
* The run-up `k` is recovered within about 5%. The reversal `k` is about 12% too large and its intervals cover 88%, so read those
  intervals as slightly too narrow.
* The run-in is biased by selection under **every** benchmark: about 2.9% measured against 0.6% true for additions.

## 9. Limits of the free-data study

* Passive AUM is an assumed share of index market cap (17% S&P 500, 2.2% Nasdaq-100), so dollar costs scale one for one with it.
  Costs in bps of AUM do not depend on it.
* Weights use full market cap: no float adjustment and no Nasdaq-100 capping.
* S&P MidCap 400 and SmallCap 600 flows are unobserved. Many S&P 500 changes are migrations, so net demand is overstated and `k` understated.
* Yahoo drops most delisted companies. Deletions that later failed are under-represented, which flatters deletion returns.
  `results/real/event_audit.csv` lists every change and why it was used or dropped.
* Changes forced by acquisitions, spin-offs, bankruptcies and domicile moves are excluded. Announcement dates come from S&P notices; Nasdaq dates
  follow its December calendar. The December 2026 Nasdaq reconstitution is not included.
* No Russell data. It is the largest annual reconstitution and the best use of proprietary data here.

## 10. Next steps with proprietary data

1. Load the full universe with your exposures. Sectors and hundreds of names per date sharpen the estimates most.
2. Add Russell, MSCI and S&P 400/600 so that migrations net correctly.
3. Supply `rank_date` and `predictions` to test anticipation, the one strategy that can capture the announcement jump.
4. Replace the default cost model, and calibrate auction liquidity from closing volumes.
