# Latent risk forecasting: a JEPA-inspired covariance experiment

Does predicting the latent structure of future market risk beat estimating covariance directly from past returns? The findings are in **[the research note](reports/research_note.md)**.

## Run

```bash
pip install -r requirements.txt      # CPU only
python -m pytest -q                  # about 20 seconds
python run.py --quick --out /tmp/q   # two seeds
python run.py                        # full run: 10 seeds, 4 worlds, 60 fits on 4 cores
python report.py                     # tables in results/, figures in reports/figures/
```

`report.py` needs `results/raw/runs.pkl`, which `run.py` writes and git ignores.

## Layout

| File | Contents |
|---|---|
| `jepa_risk/simulate.py` | market with known daily covariance, regimes, spillovers; oracle forecast |
| `jepa_risk/features.py` | factor risk model, point-in-time inputs, rolling betas |
| `jepa_risk/classical.py` | sample, Ledoit-Wolf, EWMA, factor-EWMA, factor-HAR |
| `jepa_risk/jepa.py` | block encoder, latent predictor, linear covariance decoder, ablations |
| `jepa_risk/evaluate.py` | covariance loss, portfolio vol, minimum variance, VaR |
| `jepa_risk/interpret.py` | latent probes, spillovers, risk drivers, vol predictability |
| `jepa_risk/experiments.py` | train/validate/test protocol and regime-switch study |
