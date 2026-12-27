# Index reconstitution study

Measures three things around index changes:

1. how additions and deletions move the stocks involved;
2. what arbitrageurs can earn by trading ahead of index funds;
3. what the same flows cost the index funds, and whether trading differently would help.

```bash
pip install -r requirements.txt
python -m indexrecon demo                    # real free data + synthetic check -> results/report.html
python -m indexrecon montecarlo              # estimator bias and coverage, about a minute
python -m indexrecon template my_data        # small example of the input layout
python -m indexrecon run my_data --out results/own
python -m pytest -q
```

Open `results/report.html` for the results. Every table is also a CSV under `results/`.
The method, its assumptions and known limits are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Using your own data

Put these files (CSV or Parquet) in one folder:

| File | Columns | |
|---|---|---|
| `panel` | `date, stock_id, ret, dollar_volume, mcap[, half_spread_bps]` | whole universe, not only index changes |
| `events` | `event_id, index_id, announce_date, trade_date[, rank_date]` | `trade_date` = last close before the change is effective |
| `weights` | `event_id, stock_id, w_before, w_after` | actual drifted weight and target weight at that close, 0 for non-members |
| `aum` | `index_id, date, passive_aum[, universe_aum]` | dollars |
| `exposures` | `date, stock_id, <factors>` | known at the start of the day; include sector dummies or an intercept |
| `factor_returns` | `date, <factors>` | used only when there are no exposures; market first |
| `predictions` | `event_id, stock_id, w_before, w_after` | optional, your forecast of the changes |

The transaction-cost model is one method. Pass your own object to `study.run(ds, cfg, cost=...)`:

```python
class HouseCost:
    def cost_frac(self, notional, adv, sigma, half_spread, days=1.0, impact_mult=1.0):
        return ...   # one-way cost as a fraction of notional, array in, array out
```

## Layout

| Module | Role |
|---|---|
| `schema` | input contract, validation, loading |
| `synthetic`, `realdata` | the two bundled datasets |
| `panel` | net demand, benchmarks, event-time returns |
| `eventstudy`, `impact` | price effect, inference, demand curve |
| `frontrun` | forecast, position sizing, walk-forward backtest, capacity |
| `passive` | implicit cost, dollar opportunity, execution alternatives |
| `study`, `report`, `validate` | orchestration, HTML report, Monte Carlo |
