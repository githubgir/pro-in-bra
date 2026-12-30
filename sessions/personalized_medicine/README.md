# AI beyond Finance: A Pathway to Personalized Medicine

Talk by Pietro Veronesi (Chicago Booth), discussant David Vogel (Voloridge).
Paper: Garassino, Odunsi, Siniscalchi and Veronesi, *A Pathway to Personalized Medicine*, 15 October 2026
([PDF](https://faculty.chicagobooth.edu/-/media/faculty/pietro-veronesi/research/garasssino_odunsi_siniscalchi_veronesi_2026.pdf)).

An equilibrium model of drug R&D: firms with different R&D costs decide whether to enter, choose a trial
size, bargain with an insurer over price, and lose the market when a rival is approved. As diseases split
into rarer genetic alterations, both the market and the trial pool shrink until nobody enters. Approving
the *process* that discovers drugs, instead of each drug, removes both effects.

```bash
python -m sessions.personalized_medicine.run     # about 5 seconds, no downloads
```

Results: [`reports/personalized_medicine`](../../reports/personalized_medicine/README.md).

| File | Contents |
|---|---|
| `model.py` | Discounting (eq. 4), approval probability (8-9), Phase III value (7), break-even price (14), entry fixed point (26-27), planner cost (19), process-based regime (20-25) |
| `data.py` | Prices and incidences from the paper's Table 1 and Figure 1, and its Tables 3-4 for comparison |
| `run.py` | Calibration, comparison, sensitivity, charts |

## What matches and what does not

- **Matches:** the price-incidence regression, the average price, the no-entry threshold, and the
  social planner's break-even prices for 10 to 5,000 alterations.
- **Off by 25% at 10,000 alterations:** each trial then has about 12 patients, so the result hinges on the
  small-sample test. The paper simulates it; this code uses the non-central t distribution. The paper does not
  state its test size, so 2.5% one-sided is assumed.
- **Insurer willingness to pay:** the paper reports $447,110. Applying its eq. 29 to all patients gives much
  less here. Averaging over targetable patients only comes closer, which may be what the authors did.
- **Process-based profits are too high:** the direction is right (prices fall and profits rise with the
  process's success rate) but levels are several times the paper's. Its Table 5 slopes imply a much smaller
  effective market or heavier discounting than eq. 20 gives with the stated parameters. I could not
  identify which, so treat the process-based dollar profits here as qualitative.

Incidences are midpoints of published ranges, as in the paper. This is a policy-economics model, not
medical or investment advice.
