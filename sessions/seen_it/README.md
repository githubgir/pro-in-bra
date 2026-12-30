# Haven't We Seen This Before? Return Predictions from 200 Years of News

Talk by Gerard Hoberg (USC Marshall). Paper: Chen, Hoberg and Zhang, draft of 28 October 2025.

**Idea.** Describe each month by its unusually active news themes. Find the 25 most similar months at
least five years back, and forecast next month's return with the average return that followed them.

```bash
python -m sessions.seen_it.run     # about 15 seconds after the first download
```

Results: [`reports/seen_it`](../../reports/seen_it/README.md).

| File | Contents |
|---|---|
| `model.py` | Abnormal themes, sparse state vectors, cosine similarity (eq. 2), SeenIt mean/risk/familiarity (eq. 3), 12-month smoothing (eq. 4), placebo peers, recursive forecasts, leave-one-theme-out importance |
| `data.py` | Public news, market and macro series |
| `run.py` | Return and macro regressions, horizon decay, out-of-sample R², timing overlay |

## Data: the main gap

The paper uses roughly 210 million digitised newspaper articles since 1815, which are not public. Two
public stand-ins replace them:

| State space | Themes | Months | Weakness |
|---|---|---|---|
| Caldara-Iacoviello news counts | 44 countries + 8 event types, with threat and act shares as tone | 1900 on | Geopolitical only |
| Bybee-Kelly-Manela-Xiu WSJ topics | 180 | 1984-2017 | Short; no tone; five-year burn-in instead of ten |

Returns are Goetzmann-Ibbotson-Peng to June 1926 and CRSP (via Ken French) after. Macro series are Shiller's.

## What matches and what does not

- **Method:** the operator recovers planted regimes in simulated data, the placebo does not, and
  forecasts are checked for look-ahead (`tests/test_seen_it.py`).
- **Return prediction does not replicate** on either stand-in, in or out of sample with the right sign.
- **Timing overlay:** no better than buy and hold on a risk-adjusted basis.

To run it on a better archive, return `(themes, tone)` monthly frames from a loader and add it to `SPACES`
in `run.py`.
