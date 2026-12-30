# Can AI Do Financial Research? LLM-Guided Hypothesis Discovery

Talk by Miao Liu (Boston College). Paper: Liu, Liu, Liu and Mei
([SSRN listing via the author's page](https://huanliu.me)). SSRN blocks automated access, so this follows the
abstract and published summaries, **not the full text**. Details such as the operator list are my own choices.

**Idea.** Let an agent propose signals in a restricted formula language, test each one through the same fixed
pipeline, feed the results back, and then ask how many survive proper multiple-testing filters.

```bash
export DSF_USER_AGENT="your-name your-email"           # the SEC asks for this
python -m sessions.hypothesis_discovery.run            # random-grammar proposer, no API needed; about 4 minutes

pip install -e ".[llm]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m sessions.hypothesis_discovery.run --claude   # 56 or more paid API calls
```

Results: [`reports/hypothesis_discovery`](../../reports/hypothesis_discovery/README.md), with every tested formula in `signals.csv`.

| File | Contents |
|---|---|
| `language.py` | 31 accounting items, 20 operators, a safe parser, unit checks and complexity limits |
| `search.py` | Propose-test-reflect loop: 8 theme pairs x 7 generations x 5 candidates; random-grammar and Claude proposers |
| `evaluate.py` | Fixed return test, Bonferroni/Holm/BHY/Bayesian filters, horse races, FF6 alphas |
| `data.py` | SEC XBRL frames and prices; year t is used from July t+1 |

## Differences from the paper

| Paper | Here |
|---|---|
| 66 items and 24 operators | 31 and 20 |
| All US stocks, about 60 years | Today's S&P 500 members from 2010 (survivorship bias) |
| Claimed novelty against 209 anomalies | Compared with 8 well-known ones |
| No untouched sample in the summaries I read | 2018-2026 holdout, never shown to the proposer |
| - | Same search repeated on shuffled returns, to measure what luck alone finds |

- **The Claude proposer has not been run on real data**: there were no API credentials. It is tested with a stub
  client. Any model may also know which anomalies worked before 2018, so treat its discovery results with care.
- SEC frames hold the latest filed value, so restated figures enter slightly early.
- Requests enable server-side fallback, so another Claude model may answer if a safety filter declines. Set
  the model with `DSF_LLM_MODEL`; the default requires 30-day data retention.
