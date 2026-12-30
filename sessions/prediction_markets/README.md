# Learning from Prediction Markets

Talk by Itay Goldstein (Wharton). Paper: Goldstein, Li and Wang, *Learning from Prediction Markets*.

**Idea.** Polymarket's 2024 election price moved before assets tied to a Trump win. The paper splits that
lead into information and noise by classifying wallets as informed or uninformed.

```bash
python -m sessions.prediction_markets.run     # under a minute; the first run downloads 2.4 million trades
```

Results: [`reports/prediction_markets`](../../reports/prediction_markets/README.md).

| File | Contents |
|---|---|
| `data.py` | Every trade on the 2024 Trump contract (public Polymarket API) and the assets of Internet Appendix Table A.1 |
| `model.py` | Daily price changes, spillover regressions (eqs. 1, 6, 7) with Driscoll-Kraay errors, trading signal (2-3), wallet classifier, 10-minute price attribution |
| `run.py` | All tests with and without election night, strategy with costs, live versus hindsight wallet labels |

## What is different here

- **Election night is tested separately.** The paper's headline regressions include the 37.7-point jump on
  5 November, which its appendix acknowledges. Here each regression is also run without that one signal,
  and without Phunware, a microcap with extreme moves.
- **Live wallet labels.** The paper labels wallets using returns after their trades, which nobody could do at
  the time. This code also labels them each week from outcomes already known.
- **Not replicated:** Reddit attention, polling and principal-component controls (PredictIt, Kalshi) need data
  that is not freely available.
- **34 of the paper's 35 listed assets.** Yahoo has no offshore yuan history (`CNH=X`).
- **Prices** come from Yahoo. Currency and crypto closes are struck after 4pm New York time, so their "next
  day" return overlaps the signal window by a few hours. Gold is the front futures contract.
- **Wallet counts** differ from the paper's, which does not say how it treats trades whose 48-hour outcome runs
  past the end of the sample. Here they are left unscored.

This is research on public data, not advice to trade prediction markets, which are restricted in some countries.
