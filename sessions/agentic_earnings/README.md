# Assessing the Benefits of Optimized Agentic AI Systems for Asset Pricing

Talk by Bradford Levy (Chicago Booth). Paper: Koijen and Levy, BFI working paper 2026-100
([PDF](https://bfi.uchicago.edu/wp-content/uploads/2026/07/BFI_WP_2026-100.pdf)).

**Idea.** Score any AI system by how much of the announcement-day return it explains beyond the earnings
surprise, then see how far optimising its instructions raises that score.

```bash
python -m sessions.agentic_earnings.run        # offline: about 10 minutes and 6 GB of memory after a 1.8 GB download

pip install -e ".[llm]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m sessions.agentic_earnings.run --llm --events 200 --budget 600     # paid API calls
```

Results: [`reports/agentic_earnings`](../../reports/agentic_earnings/README.md).

| File | Contents |
|---|---|
| `data.py` | Transcripts, surprises, event-day rule (eq. 5), VTI-adjusted returns (6), surprise (7), percentile ranks (8) |
| `benchmark.py` | R² and gain over the surprise (3) with paired bootstrap intervals, early/late split, first-stage residual (9) |
| `text.py` | Offline predictors: a word list and ridge regressions on words, retrained each January |
| `agent.py` | Claude predictor with structured output |
| `optimise.py` | GEPA prompt search (Pareto pool, reflection, call budget) and the ACE rulebook (vote, add, revise, prune) |

## Status and limits

- **The Claude, GEPA and ACE parts have not been run on real data**: there were no API credentials. Tests run
  them against a scripted model, and the request format was checked against the SDK with a mock server.
- **Cost:** a run makes about `budget` calls for GEPA, plus one per early event for ACE, plus three per late event.
  Each sends a full transcript of roughly 12,000 tokens. The paper cuts this with summaries; this code does not.
- **Look-ahead:** the paper scores predictions made in real time. These events are historical, so a language model
  may have seen the outcomes. Only quarters after its knowledge cutoff give a clean test.
- **Sample:** today's S&P 500 members, 2018 to mid-2024 for surprises. The paper covers 1,849 firms of all sizes in 2025Q4.
- **Refusals:** requests enable server-side fallback, so another Claude model may answer if a safety filter
  declines. Set the model with `DSF_LLM_MODEL`; the default requires 30-day data retention.

Data: [transcripts](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts) (MIT) and
[surprises](https://huggingface.co/datasets/sovai/earnings_surprise) (no licence stated; check before commercial use).
