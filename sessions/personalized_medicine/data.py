"""Hand-collected inputs from the paper: Table 1 prices and Figure 1 / Table 1 incidences."""
import pandas as pd

WEEKS = 52

# Best available treatment per alteration (paper, Figure 6 note), price per week from Table 1.
# Incidence is the midpoint of the reported range; NTRK uses the 0.1% quoted in the introduction.
BEST_TREATMENTS = pd.DataFrame(
    [
        ("EGFR", "Osimertinib", 0.145, 4394),
        ("KRAS G12C", "Sotorasib", 0.095, 5419),
        ("ALK", "Lorlatinib", 0.050, 5322),
        ("BRAF", "Encorafenib+Binimetinib", 0.030, 7402),
        ("MET ex14", "Capmatinib", 0.030, 6232),
        ("HER2", "Trastuzumab deruxtecan", 0.025, 4943),
        ("ROS1", "Repotrectinib", 0.015, 7667),
        ("RET", "Pralsetinib", 0.015, 5556),
        ("EGFR ex20", "Amivantamab", 0.013, 7709),
        ("NTRK", "Larotrectinib", 0.001, 10101),
    ],
    columns=["alteration", "drug", "incidence", "price_week"],
).set_index("alteration")
BEST_TREATMENTS["price"] = BEST_TREATMENTS["price_week"] * WEEKS

NON_TARGETABLE_SHARE = 0.535
IMMUNOTHERAPY_PRICE = 202_592.0
N_RARE_RESIDUAL = 10  # the unlisted share of patients is spread over ten extremely rare alterations
PAPER_WILLINGNESS = 447_110.4  # C/q reported in Section 6.3
VSLY_RANGE = (231_000.0, 754_000.0)  # HHS value of a statistical life year

# Table 3 panel A: social-planner break-even price by number of alterations and R&D cost ($m).
PAPER_TABLE3 = pd.DataFrame(
    {50: [31330, 39000, 53230, 71490, 97920, 158620, 256220, 493010, 1696020, 6619730],
     100: [35580, 45950, 67490, 96690, 143440, 261330, 456650, 929820, 3333420, 13173540],
     500: [69560, 101560, 181570, 298270, 507590, 1083070, 2060100, 4424360, 16432620, 65604070]},
    index=pd.Index([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000], name="n"), dtype=float)

# Table 4 panel A, survival 0.8: private PBDD price and PV of future profits ($bn).
PAPER_TABLE4 = pd.DataFrame(
    {"price": [355243.8, 340618.5, 310152.2, 294919.1, 285779.2, 279685.9, 275333.6, 272069.4, 269530.5],
     "pv_bn": [0.1771, 0.3079, 0.5939, 0.8800, 1.1660, 1.4521, 1.7382, 2.0242, 2.3103]},
    index=pd.Index([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], name="q_t"))
