# A Pathway to Personalized Medicine: model calibration

Under molecule-by-molecule approval, no firm enters for alterations below **0.052%** of lung-cancer patients (paper: 0.06%). Approving the discovery *process* removes that floor, because neither the trial size nor the market depends on how rare an alteration is.

## Check against the paper

| Quantity                                   | This model         | Paper              |
|:-------------------------------------------|:-------------------|:-------------------|
| Average price of targeted therapies ($)    | 280,390            | 280,980            |
| log(price) on log(incidence), R²           | 0.70               | 0.70               |
| Incidence below which nobody enters        | 0.052%             | 0.06%              |
| Insurer willingness to pay C/q, eq. 29 ($) | 302,043            | 447,110            |
| Same, over targetable patients only ($)    | 398,966            | 447,110            |
| Table 3 break-even prices, median |error|  | 2.7%               | -                  |
| Table 3 break-even prices, largest |error| | 25.5%              | -                  |
| PBDD price range at the paper's C/q ($)    | 253,596 to 283,338 | 269,531 to 355,244 |

## Equilibrium by alteration, observed prices

|           |   incidence_pct |      price |   breakeven |   max_price |   entry_mu |   success_pi |   approval |   enrolment |   pv_musd |
|:----------|----------------:|-----------:|------------:|------------:|-----------:|-------------:|-----------:|------------:|----------:|
| EGFR      |           14.50 | 228,488.00 |  128,987.45 |  327,988.55 |       1.00 |         0.11 |       0.68 |    5,769.62 |  1,210.50 |
| KRAS G12C |            9.50 | 281,788.00 |  159,802.53 |  403,773.47 |       1.00 |         0.11 |       0.68 |    4,913.18 |    972.03 |
| ALK       |            5.00 | 276,744.00 |  160,273.14 |  393,214.86 |       1.00 |         0.11 |       0.67 |    3,159.39 |    487.55 |
| BRAF      |            3.00 | 384,904.00 |  223,981.53 |  545,826.47 |       0.92 |         0.10 |       0.67 |    2,897.15 |    434.64 |
| MET ex14  |            3.00 | 324,064.00 |  189,440.55 |  458,687.45 |       0.83 |         0.09 |       0.67 |    2,712.43 |    392.85 |
| HER2      |            2.50 | 257,036.00 |  152,291.52 |  361,780.48 |       0.64 |         0.07 |       0.67 |    2,313.60 |    303.25 |
| ROS1      |            1.50 | 398,684.00 |  236,693.38 |  560,674.62 |       0.61 |         0.07 |       0.66 |    1,875.00 |    289.62 |
| RET       |            1.50 | 288,912.00 |  174,094.49 |  403,729.51 |       0.49 |         0.05 |       0.66 |    1,875.00 |    231.63 |
| EGFR ex20 |            1.30 | 400,868.00 |  239,182.02 |  562,553.98 |       0.56 |         0.06 |       0.66 |    1,625.00 |    264.00 |
| NTRK      |            0.10 | 525,252.00 |  420,372.36 |  630,131.64 |       0.04 |         0.00 |       0.56 |      125.00 |     20.29 |

`entry_mu` is the chance a potential entrant starts R&D; `success_pi` the chance it arrives approved; `enrolment` is expected Phase III patients with the alteration.

![Entry incentives fall to zero as alterations get rarer](entry.png)

## Social planner: break-even price per patient-year (paper Table 3)

|     n |   $50m R&D |   $100m R&D |   $500m R&D |
|------:|-----------:|------------:|------------:|
|    10 |     31,482 |      36,541 |      75,518 |
|    20 |     39,895 |      49,954 |     127,443 |
|    50 |     53,370 |      71,713 |     213,022 |
|   100 |     68,966 |      98,132 |     323,285 |
|   200 |     93,815 |     141,915 |     521,516 |
|   500 |    157,024 |     261,262 |   1,095,160 |
|  1000 |    262,787 |     467,370 |   2,104,037 |
|  2000 |    502,107 |     939,545 |   4,439,053 |
|  5000 |  1,572,658 |   3,069,578 |  15,044,936 |
| 10000 |  4,972,784 |   9,857,567 |  48,935,831 |

With $500m of R&D per drug, cost passes the top of the HHS value-of-a-life-year range ($754,000) at about 330 alterations.

![Break-even cost by number of alterations under both regimes](planner_cost.png)

## Process-based approval, survival 0.8 (paper Table 4)

|   Q_T |   price_own_wtp |       price |   paper_price |   breakeven |   pv_bn |   paper_pv_bn |   entry_mu |
|------:|----------------:|------------:|--------------:|------------:|--------:|--------------:|-----------:|
| 0.100 |     210,658.305 | 283,337.593 |   355,243.800 | 119,564.786 |   1.369 |         0.177 |      1.000 |
| 0.200 |     194,073.191 | 266,668.173 |   340,618.500 |  86,225.946 |   3.018 |         0.308 |      1.000 |
| 0.300 |     188,509.144 | 261,086.859 |   310,152.200 |  75,063.318 |   4.667 |         0.594 |      1.000 |
| 0.400 |     185,724.193 | 258,286.795 |   294,919.100 |  69,463.190 |   6.319 |         0.880 |      1.000 |
| 0.500 |     184,049.915 | 256,602.893 |   285,779.200 |  66,095.386 |   7.972 |         1.166 |      1.000 |
| 0.600 |     182,928.175 | 255,477.250 |   279,685.900 |  63,844.099 |   9.628 |         1.452 |      1.000 |
| 0.700 |     182,127.552 | 254,672.604 |   275,333.600 |  62,234.808 |  11.284 |         1.738 |      1.000 |
| 0.800 |     181,524.971 | 254,066.822 |   272,069.400 |  61,023.245 |  12.946 |         2.024 |      1.000 |
| 0.900 |     181,055.910 | 253,596.499 |   269,530.500 |  60,082.598 |  14.604 |         2.310 |      1.000 |

`Q_T` is the probability that the process finds a treatment. Prices fall and profits rise with it, as in Proposition 8. `price` uses the paper's C/q of $447,110 so the two price columns are comparable; `price_own_wtp` uses this model's own C/q. Profits come out well above the paper's: see the session README.

## Sensitivity of the traditional regime

|                       |   entry cutoff (% of patients) |   break-even at n=1000, $500m R&D |
|:----------------------|-------------------------------:|----------------------------------:|
| base                  |                          0.052 |                     2,104,037.227 |
| test size 5%          |                          0.049 |                     2,033,863.074 |
| R&D floor $25m        |                          0.028 |                     2,156,686.869 |
| Phase I success 25%   |                          0.036 |                     1,553,927.257 |
| discount rate 8%      |                          0.031 |                     1,346,914.477 |
| all patients eligible |                          0.042 |                     1,864,798.742 |
