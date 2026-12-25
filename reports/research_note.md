# Predictive latent representations for covariance estimation: a first experiment

**Question.** Does predicting the latent structure of future market risk give better estimates of portfolio risk than estimating covariance directly from historical returns?

**Answer.** Yes against covariance estimated from asset returns, but the credit belongs mostly to the factor structure, not to JEPA.

- In a market with changing volatility, the JEPA model's portfolio-vol error is 15.1%, against 17.7% for EWMA and 18.9% for Ledoit-Wolf and the sample covariance. Its minimum-variance portfolio carries 5.6% excess vol against 10.6–11.3%.
- A linear HAR regression on the same factor data does better still: 13.4% error and 4.5% excess vol.
- A plain factor-EWMA ties with JEPA (15.2%).
- What JEPA does offer is a readable state: one latent block per risk driver, each tracking its own driver and almost nothing else.

All results are simulated. They show what is possible in a market built like this one, not what will happen in real markets.

## Setup

**Market.** 20 assets, 5 factors, 6,250 days. Each day's true covariance is known. There are four risk blocks with separate volatility dynamics: market, macro (rates, credit), style (value, momentum) and residual. Regimes switch between calm and a stress in one block.

| World | What it adds |
|---|---|
| static | constant covariance |
| clustering | persistent vol and regimes, blocks independent |
| structured | macro vol leads market vol, leverage effect, macro shocks turn into market stress |
| beta break | structured, with loadings changing half way through the test |

**Task.** Forecast the average daily covariance over the next 20 days. Train on 3,500 days, validate on 750, test on 2,000. Results average 10 simulated markets.

**The four competing methods.** Sample covariance, Ledoit-Wolf, EWMA, and JEPA. Windows and decay rates are tuned on validation likelihood.

**Controls.** These separate the effect of JEPA from the effect of its ingredients.

| Control | What it isolates |
|---|---|
| Factor-EWMA, Factor-HAR | same factor data and risk model, no neural network |
| Direct NN | same network trained end to end on covariance likelihood |
| Random encoder | same network, encoder never trained |
| "+ anchor" variants | forecast the change from today's EWMA vol instead of the level |
| Oracle | knows the true state today; the best any forecaster could do |

The factor methods and JEPA see noisy factor returns as well as asset returns. The first three methods see asset returns only.

**JEPA model.** An encoder turns 120 days into a latent state. A predictor forecasts the latent state of the *next* 20 days, as computed by a slowly updated copy of the encoder. No covariance enters this training. A linear decoder, fitted afterwards on the frozen predicted latent, produces factor vols, factor correlations and residual vol.

The encoder is split into blocks. The market block sees only market data, the macro block only macro data, and so on. Only the predictor may mix them. A fifth "free" block has no name and sees co-movement and return signs.

## Results

![Portfolio vol error by world](figures/1_overview.png)

*Root mean squared log error of forecast vol against true vol, over 23 portfolios. Bars show standard errors across 10 markets.*

Structured world:

| Method | Vol error | Stein loss | Min-variance excess vol | Stein loss, t-stat vs JEPA |
|---|---|---|---|---|
| Sample | 18.9% | 1.34 | 11.3% | +5.0 |
| Ledoit-Wolf | 18.9% | 1.29 | 11.1% | +5.1 |
| EWMA | 17.7% | 1.29 | 10.6% | +5.8 |
| **JEPA** | **15.1%** | **0.69** | **5.6%** | |
| JEPA + anchor | 15.0% | 0.64 | 6.0% | -0.8 |
| Factor-EWMA | 15.2% | 0.69 | 6.7% | +0.1 |
| Factor-HAR | 13.4% | 0.52 | 4.5% | -2.9 |
| Direct NN | 14.8% | 0.67 | 5.8% | -0.5 |
| Random encoder | 16.3% | 0.87 | 6.5% | +2.2 |
| Random encoder + anchor | 15.1% | 0.64 | 5.8% | -0.6 |
| Oracle | 9.7% | 0.26 | 1.9% | -6.2 |

*Stein loss measures distance from the true covariance matrix; zero is perfect. A positive t-stat means worse than JEPA. It is paired across the 10 markets.*

VaR does not separate the methods here: every 95% VaR is breached on 5.0–5.4% of days, because errors in quiet and stressed periods offset.

## Where JEPA helps

- **Against return-only covariance when vol moves.** The gain is large and appears in both dynamic worlds. Those worlds share seeds, so they are not independent confirmations.
- **Its training does something.** It beats an untrained encoder (t = 2.2).
- **After stress ends.** 5–40 days after a residual shock ends, its vol error is 11% against 25% for factor-EWMA, which stays elevated. Factor-HAR does as well (12%).
- **Interpretability,** covered below.

## Where it does not

- **Against a good linear model.** Factor-HAR wins in both dynamic worlds and at every training length tested.
- **As an add-on.** With today's EWMA vol as the anchor, the trained latent (0.635) is no better than a random one (0.640). It adds nothing measurable to the current vol level.
- **With less data.** At 750 training days JEPA's Stein loss is 1.02, against 0.75 for factor-EWMA. Self-supervision did not reduce the need for data.
- **During persistent or unusual stress.** It pulls forecasts back towards normal too early. 25–60 days into a residual shock its error is 24%, against 11% for factor-EWMA. For a market shock twice as severe as any in training it is 15% against 10%.
- **After betas change.** Error doubles from 14% to 29%, as it does for every method with fixed loadings. Plain EWMA (18.5%) is then better. Re-estimating betas on 250 days cuts JEPA's error to 17%, for a small cost before the break (14.8% against 14.4%).

![Error around a forced regime switch](figures/2_regime_switch.png)

*Error starts rising before day 0 because the 20-day target already includes stressed days. No method can foresee a forced switch.*

## What the latent state means

![What the latent blocks encode](figures/3_latent_blocks.png)

- **Each block tracks its own driver** (panel A). A probe recovers 53% of the variation in market vol, 52% for macro, 30% for style and 64% for residual. Separation between blocks is partly by design, since each sees only its own data. How much each one captures is a real result.
- **The macro-to-market channel is found, though weakly** (panels B and C). Shuffling the macro block costs the market vol forecast 0.09 of R² on average (t = 3.1). In the clustering world, where no such channel exists, it costs nothing (t = -0.4). The response measure in panel C is less reliable: it shows a smaller false effect in that placebo world.
- **The free block found nothing useful.** It was meant to discover the changing market–rates correlation. A probe recovers 3% of it.

### Risk drivers

![Risk drivers over time](figures/5_risk_drivers.png)

*One example market.*

Labelling each day by the block with the most abnormal forecast vol:

| Source of vols | Accuracy | Average accuracy per state |
|---|---|---|
| JEPA | 69% | 38% |
| Factor-HAR | 74% | 43% |
| Factor-EWMA | 76% | 64% |
| True vols | 86% | 88% |

JEPA labels are conservative. It calls calm days calm 90% of the time, but finds only 47% of residual, 36% of market, 16% of style and 9% of macro stress days. **For naming today's driver, use current vol, not a forecast that already assumes mean reversion.**

JEPA's forecast risk shares for the equal-weight portfolio are only slightly closer to the truth than a constant risk model (3.0 against 3.4 points of average error).

### Which volatilities are predictable?

![Vol predictability by horizon](figures/4_vol_predictability.png)

R² for the next 20 days' log vol (median across markets):

| | Market | Macro | Style | Residual |
|---|---|---|---|---|
| JEPA | 0.34 | 0.32 | 0.01 | 0.35 |
| Factor-HAR | 0.40 | 0.45 | 0.12 | 0.51 |
| Factor-EWMA | 0.18 | 0.41 | 0.03 | 0.29 |
| Oracle | 0.69 | 0.80 | 0.56 | 0.71 |

- On the best feasible forecaster (HAR), residual and macro vol are the most predictable and style vol the least, matching the persistence built into the simulator.
- Predictability fades with horizon. Style vol has almost none left by 40 days.
- The gap to the oracle is large everywhere. Much of the difficulty is measuring *today's* state from noisy returns, so intraday data may help more than a better network.

## Caveats

- **The simulator favours factor models.** The factors are the true ones, observed with modest noise. Real factor models are misspecified, which would shrink the advantage of every factor-based method, JEPA included.
- **Volatility here is close to linear in logs,** which suits HAR. JEPA could do better where the dynamics are strongly nonlinear or the inputs are richer.
- **Tuning.** JEPA's design was chosen from a few variants on four separate development markets that are not reported. More tuning might narrow the gap to HAR.
- **Return-only baselines are basic.** They chose the longest window or slowest decay on offer, because 20 assets need long histories. DCC-GARCH was not tested and would be a stronger rival.
- **Ten markets** is enough for the large gaps, not for the small ones. Treat differences with |t| below about 2.3 as ties; the gain over the random encoder is at that edge.

## What I would try next

1. **Forecast the residual of HAR** with the JEPA latent, to test whether it holds any information HAR lacks.
2. **Pretrain across many markets,** then adapt to one. That is where self-supervised learning should pay, and this experiment did not test it.
3. **Use richer inputs** such as realised vol, implied vol and macro releases.
4. **Test on real data** with published factors, adding DCC-GARCH.

*Full tables are in `results/`. See the README to reproduce them.*
