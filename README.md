# Data Science in Finance Conference: session implementations

Working Python implementations of the six research talks at the
[10th Annual Data Science in Finance Conference](https://www.sqa-us.org/10th-annual-data-science-in-finance-conference)
(CFA Society New York / SQA, 8 January 2027). Each talk lives on its own branch, forked from this one.

| Session | Speaker | Branch |
|---|---|---|
| Asymmetric Reversals | Kent Daniel | `claude/dsf-1-asymmetric-reversals` |
| Haven't We Seen This Before? Return Predictions from 200 Years of News | Gerard Hoberg | `claude/dsf-2-seen-it-news` |
| Learning from Prediction Markets | Itay Goldstein | `claude/dsf-3-prediction-markets` |
| AI beyond Finance: A Pathway to Personalized Medicine | Pietro Veronesi | `claude/dsf-4-personalized-medicine` |
| Can AI Do Financial Research? LLM-Guided Hypothesis Discovery | Miao Liu | `claude/dsf-5-llm-hypothesis-discovery` |
| Assessing the Benefits of Optimized Agentic AI Systems for Asset Pricing | Bradford Levy | `claude/dsf-6-agentic-earnings` |

The welcome, retrospective and closing slots have no research content to implement.

## Layout

- `qcore/`: shared toolkit. `stats` (Newey-West, Driscoll-Kraay, Fama-MacBeth, out-of-sample R²),
  `portfolio` (sorts, backtests with costs, volatility targeting, attribution), `data` (cached free
  data) and `report` (markdown + charts).
- `sessions/<name>/`: one package per talk, on that talk's branch.
- `reports/<name>/`: generated results, on that talk's branch.

## Setup

```bash
pip install -e ".[test]"
pytest
```

Downloads are cached in `.cache/` (move it with `DSF_CACHE`). The SEC asks automated clients to
identify themselves: export `DSF_USER_AGENT="your-name your-email"` before running a session that uses it.
