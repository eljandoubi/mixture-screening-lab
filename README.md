# mixture-screening-lab

When a surrogate trained on measured solubilities of drugs in solvent mixtures is asked about a drug it has never seen, how far can its ranking of formulations be trusted, and how many measurements on the new drug does a surrogate-guided search save compared with choosing formulations at random?

The study uses one public table, five models and four experiments (E0 to E3). The protocol and the claims below were committed before any experiment ran. What changed or was added after results were visible is listed under "Changes to the protocol".

## Results

[//]: # (table:headline)

- RMSE on the label: 0.105 for the best model (HGB) on a random split by measurement, 0.915 for the best model (HGB) on drugs that are not in the training rows, and 1.063 for the mean of the training labels. The shift of HGB from random to new drugs is +0.809 with a 95 percent interval of [+0.725, +0.898].
- Inside a drug that the model has not seen, the ensemble ranks the formulations of that drug with a median Spearman rho of 0.755 (95 percent interval [0.697, 0.805], 124 drugs); ranking by the temperature alone gives a median of 0.404.
- With 20 measurements on a new drug (123 drugs), random picks find 0.146 of its top 10 percent of formulations on average (exact). Greedy picks find 0.639 (difference +0.493, 95 percent interval [+0.461, +0.528]), the share that random picks reach with 115.6 measurements. UCB picks find 0.637 (difference +0.492, 95 percent interval [+0.459, +0.527]), the share that random picks reach with 115.2 measurements.

[//]: # (/table:headline)

Every number in this section is copied from `results/*.json` by `scripts/report.py`, and a test compares each table with this file. Intervals are 95 percent bootstrap intervals that resample drugs, not rows. E1 has 3 repetitions of 5-fold splits; E2 has 124 held-out drugs, each with 3 seeds of the base ensemble.

In short: on a new drug the level of the label is hard to predict, and the order of its formulations is much easier. The best model is only a little better than the mean of the training labels (RMSE 0.915 against 1.063). Yet the ensemble orders the formulations of a new drug with a median Spearman rho of 0.755. A search guided by it finds several times more of the best formulations than random picks with the same budget.

### E0: what can be predicted at all

[//]: # (table:e0)

| Part of the label variance | Share |
| --- | --- |
| between drugs | 0.676 |
| between solvent systems of one drug | 0.139 |
| between compositions of one drug and solvent system | 0.146 |
| within a mixture (temperature, repeated entries) | 0.039 |

[//]: # (/table:e0)

A new drug brings its own level: 0.676 of the label variance lies between drugs, and only what the structure of a drug says about its level can be learned from other drugs.

### E1: random split against new drugs and new solvent systems

![RMSE of the label by split and model](results/fig_splits.png)

[//]: # (table:e1_metrics)

| Split | Model | RMSE | MAE | Spearman | Spearman within drug |
| --- | --- | --- | --- | --- | --- |
| random | global mean | 1.044 ± 0.000 | 0.840 ± 0.000 | -0.015 ± 0.006 | -0.001 ± 0.008 |
| random | drug mean | 0.598 ± 0.000 | 0.442 ± 0.000 | 0.803 ± 0.000 | -0.139 ± 0.006 |
| random | ridge | 0.478 ± 0.000 | 0.344 ± 0.000 | 0.889 ± 0.000 | 0.552 ± 0.003 |
| random | HGB | 0.105 ± 0.001 | 0.074 ± 0.000 | 0.995 ± 0.000 | 0.962 ± 0.000 |
| random | Deep Sets | 0.129 ± 0.002 | 0.090 ± 0.002 | 0.992 ± 0.000 | 0.965 ± 0.002 |
| by drug | global mean | 1.063 ± 0.009 | 0.853 ± 0.008 | -0.216 ± 0.043 | 0.000 ± 0.000 |
| by drug | drug mean | 1.063 ± 0.009 | 0.853 ± 0.008 | -0.216 ± 0.043 | 0.000 ± 0.000 |
| by drug | ridge | 0.979 ± 0.009 | 0.787 ± 0.012 | 0.337 ± 0.008 | 0.491 ± 0.008 |
| by drug | HGB | 0.915 ± 0.021 | 0.727 ± 0.025 | 0.405 ± 0.021 | 0.551 ± 0.010 |
| by drug | Deep Sets | 0.996 ± 0.039 | 0.800 ± 0.041 | 0.390 ± 0.009 | 0.694 ± 0.071 |
| by solvent system | global mean | 1.047 ± 0.001 | 0.843 ± 0.001 | -0.088 ± 0.026 | -0.002 ± 0.007 |
| by solvent system | drug mean | 0.681 ± 0.013 | 0.506 ± 0.011 | 0.731 ± 0.018 | -0.290 ± 0.013 |
| by solvent system | ridge | 0.619 ± 0.011 | 0.458 ± 0.012 | 0.795 ± 0.010 | 0.392 ± 0.016 |
| by solvent system | HGB | 0.428 ± 0.010 | 0.303 ± 0.010 | 0.899 ± 0.006 | 0.705 ± 0.013 |
| by solvent system | Deep Sets | 0.429 ± 0.037 | 0.296 ± 0.027 | 0.905 ± 0.014 | 0.752 ± 0.024 |
| by drug and system | HGB | 0.419 ± 0.010 | 0.299 ± 0.009 | 0.902 ± 0.008 | 0.715 ± 0.034 |

[//]: # (/table:e1_metrics)

Mean and standard deviation over the 3 repetitions. On a new drug the drug mean is the global mean, because a new drug has no training rows. The negative within-drug Spearman rho of the drug mean on the random and solvent-system splits is an artifact of a leave-out mean: the training mean of a fold is low when its held-out rows are high. It is not a finding about solubility.

Shift from the random split to the other two splits, with intervals over drugs:

[//]: # (table:e1_shift)

| Model | RMSE, drug split minus random | Spearman within drug, drug split minus random | RMSE, system split minus random | Spearman within drug, system split minus random |
| --- | --- | --- | --- | --- |
| ridge | +0.502 [+0.415, +0.594] | -0.062 [-0.097, -0.031] | +0.141 [+0.114, +0.171] | -0.161 [-0.201, -0.126] |
| HGB | +0.809 [+0.725, +0.898] | -0.412 [-0.461, -0.361] | +0.323 [+0.291, +0.354] | -0.257 [-0.294, -0.221] |
| Deep Sets | +0.867 [+0.775, +0.966] | -0.270 [-0.314, -0.232] | +0.300 [+0.268, +0.333] | -0.213 [-0.252, -0.175] |

[//]: # (/table:e1_shift)

Difference in RMSE between two models on the same split, with intervals over drugs:

[//]: # (table:e1_pairs)

| RMSE difference | Random split | Split by drug | Split by solvent system |
| --- | --- | --- | --- |
| Deep Sets minus drug mean | -0.469 [-0.525, -0.416] | -0.066 [-0.176, +0.045] | -0.251 [-0.307, -0.201] |
| Deep Sets minus HGB | +0.024 [+0.014, +0.034] | +0.082 [+0.009, +0.159] | +0.001 [-0.028, +0.029] |
| Deep Sets minus ridge | -0.348 [-0.398, -0.302] | +0.017 [-0.038, +0.076] | -0.189 [-0.229, -0.150] |
| HGB minus drug mean | -0.493 [-0.551, -0.440] | -0.148 [-0.226, -0.065] | -0.252 [-0.320, -0.196] |
| HGB minus ridge | -0.372 [-0.423, -0.325] | -0.065 [-0.122, -0.012] | -0.190 [-0.240, -0.145] |
| ridge minus drug mean | -0.120 [-0.150, -0.090] | -0.083 [-0.180, +0.011] | -0.062 [-0.097, -0.026] |

[//]: # (/table:e1_pairs)

Test rows that have a training twin (same drug, solvents and mole fractions, another temperature), and the MAE of the random split with and without a twin:

[//]: # (table:e1_twins)

| Split | Test rows with a training twin | MAE of the nearest-temperature twin |
| --- | --- | --- |
| random | 0.997 ± 0.000 | 0.081 ± 0.000 |
| by drug | 0.000 ± 0.000 | none |
| by solvent system | 0.001 ± 0.000 | 0.000 ± 0.000 |
| by drug and system | 0.001 ± 0.000 | 0.000 ± 0.000 |

| Model, random split | MAE with a twin | MAE without a twin |
| --- | --- | --- |
| global mean | 0.840 ± 0.000 | 0.860 ± 0.035 |
| drug mean | 0.443 ± 0.000 | 0.377 ± 0.029 |
| ridge | 0.344 ± 0.000 | 0.334 ± 0.009 |
| HGB | 0.073 ± 0.000 | 0.159 ± 0.011 |
| Deep Sets | 0.090 ± 0.002 | 0.133 ± 0.015 |

[//]: # (/table:e1_twins)

Comparison with the published levels (claims 2 and 3):

[//]: # (table:e1_published)

| Setting | Value |
| --- | --- |
| global mean, random split, per-fold MAE | 0.840 ± 0.006 |
| drug mean, random split, per-fold MAE | 0.442 ± 0.006 |
| ridge, random split, per-fold MAE | 0.344 ± 0.005 |
| HGB, random split, per-fold MAE | 0.074 ± 0.001 |
| Deep Sets, random split, per-fold MAE | 0.090 ± 0.003 |
| HGB, split by drug and solvent system, MAE over seeds | 0.299 ± 0.009 |
| HGB, published fold 0 of the benchmark, MAE | 0.076 |

[//]: # (/table:e1_published)

- Random splits look much better than what a new drug gets (claim 1 holds). HGB has an RMSE of 0.105 on the random split and 0.915 on new drugs, where the mean of the training labels has 1.063. The shift is above 0 for all three models; the solvent-system split sits in between (+0.323 for HGB).
- The random split works as a lookup. 0.997 of its test rows have a twin in the training rows, and copying the label of the twin nearest in temperature has an MAE of 0.081, against 0.074 for HGB. No test row of the drug split has a twin (0.000), and 0.001 of the solvent-system rows do.
- Inside a new drug the order is partly kept: the Spearman rho inside a drug falls from 0.962 for HGB on the random split to 0.551 on new drugs. Deep Sets keeps 0.694 (0.965 on the random split), with a larger spread over repetitions (0.071).
- In RMSE neither network beats gradient boosting here: Deep Sets minus HGB is +0.024 on the random split and +0.082 on new drugs (both intervals above 0) and +0.001 on new solvent systems (the interval contains 0). Deep Sets does keep the order inside a new drug better than HGB (0.694 against 0.551 for the Spearman rho inside a drug).
- On new drugs only HGB is clearly better in RMSE than the mean of the training labels: HGB minus drug mean is -0.148 [-0.226, -0.065], while the intervals of Deep Sets (-0.066 [-0.176, +0.045]) and of ridge (-0.083 [-0.180, +0.011]) contain 0.
- Claim 2 holds in its order-of-magnitude form (best per-fold MAE 0.074, under the limit of 0.13) and claim 3 holds (HGB MAE 0.299 on the split by drug and solvent system, within 0.15 of the published 0.33). The two published setups differ from mine, so both comparisons say only that the levels are of the same size (Method notes).

### E2: how far the ranking can be trusted and what a search saves

![recall of the top 10 percent against the budget](results/fig_campaigns.png)

![Spearman rho inside each held-out drug](results/fig_ranking.png)

[//]: # (table:e2_ranking)

| Ranking of all candidates by the base ensemble | Value |
| --- | --- |
| drugs | 124 |
| candidates per drug: minimum, median, maximum | 30, 189, 684 |
| candidates in the top 10 percent of a drug: median | 19 |
| median Spearman rho inside a drug | 0.755 [0.697, 0.805] |
| mean Spearman rho inside a drug | 0.609 |
| share of drugs with rho at least 0.5 | 0.742 |
| median per seed | 0.761, 0.768, 0.757 |
| median rho of the drugs whose base models trained at most 5 epochs on average, and of the others | 0.677, 0.813 |
| control: median Spearman rho inside a drug of the temperature alone | 0.404 [0.371, 0.453] |
| control: share of drugs with rho at least 0.5, temperature alone | 0.347 |

[//]: # (/table:e2_ranking)

[//]: # (table:e2_budgets)

| Budget | Drugs | Strategy | Recall of the top 10 percent | Recall minus exact random | Equivalent random budget | Best value found | Hit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 124 | random (exact) | 0.037 | 0 | 5.0 | 0.859 | 0.423 |
| 5 | 124 | random (simulated) | 0.034 [0.028, 0.041] | -0.003 [-0.008, +0.003] | 4.9 | 0.859 | 0.425 |
| 5 | 124 | greedy | 0.204 [0.171, 0.241] | +0.166 [+0.136, +0.201] | 31.4 | 0.925 | 0.793 |
| 5 | 124 | UCB | 0.200 [0.168, 0.235] | +0.162 [+0.133, +0.195] | 31.1 | 0.922 | 0.801 |
| 5 | 124 | greedy, base model only | 0.204 [0.171, 0.241] | +0.166 [+0.136, +0.201] | 31.4 | 0.925 | 0.793 |
| 5 | 124 | correction only | 0.035 [0.028, 0.041] | -0.003 [-0.008, +0.003] | 4.9 | 0.859 | 0.417 |
| 5 | 124 | highest temperature | 0.089 [0.067, 0.113] | +0.052 [+0.030, +0.073] | 13.6 | 0.861 | 0.516 |
| 10 | 124 | random (exact) | 0.075 | 0 | 10.0 | 0.912 | 0.674 |
| 10 | 124 | random (simulated) | 0.072 [0.062, 0.083] | -0.003 [-0.009, +0.004] | 10.1 | 0.911 | 0.653 |
| 10 | 124 | greedy | 0.387 [0.338, 0.436] | +0.312 [+0.272, +0.355] | 61.2 | 0.969 | 0.925 |
| 10 | 124 | UCB | 0.387 [0.340, 0.437] | +0.312 [+0.273, +0.354] | 61.5 | 0.968 | 0.922 |
| 10 | 124 | greedy, base model only | 0.339 [0.294, 0.387] | +0.264 [+0.222, +0.307] | 55.8 | 0.951 | 0.847 |
| 10 | 124 | correction only | 0.229 [0.197, 0.265] | +0.154 [+0.129, +0.183] | 31.3 | 0.955 | 0.839 |
| 10 | 124 | highest temperature | 0.227 [0.191, 0.264] | +0.152 [+0.121, +0.183] | 31.8 | 0.948 | 0.871 |
| 20 | 123 | random (exact) | 0.146 | 0 | 20.0 | 0.947 | 0.903 |
| 20 | 123 | random (simulated) | 0.135 [0.115, 0.157] | -0.011 [-0.021, -0.001] | 19.2 | 0.945 | 0.902 |
| 20 | 123 | greedy | 0.639 [0.594, 0.685] | +0.493 [+0.461, +0.528] | 115.6 | 0.990 | 1.000 |
| 20 | 123 | UCB | 0.637 [0.592, 0.684] | +0.492 [+0.459, +0.527] | 115.2 | 0.990 | 1.000 |
| 20 | 123 | greedy, base model only | 0.509 [0.455, 0.562] | +0.364 [+0.320, +0.407] | 91.2 | 0.976 | 0.946 |
| 20 | 123 | correction only | 0.498 [0.445, 0.554] | +0.353 [+0.311, +0.396] | 78.6 | 0.980 | 0.946 |
| 20 | 123 | highest temperature | 0.383 [0.334, 0.435] | +0.237 [+0.201, +0.274] | 56.6 | 0.977 | 0.927 |
| 40 | 101 | random (exact) | 0.198 | 0 | 40.0 | 0.966 | 0.991 |
| 40 | 101 | random (simulated) | 0.190 [0.170, 0.214] | -0.008 [-0.017, +0.002] | 39.2 | 0.962 | 0.983 |
| 40 | 101 | greedy | 0.804 [0.763, 0.844] | +0.606 [+0.569, +0.644] | 194.3 | 0.992 | 1.000 |
| 40 | 101 | UCB | 0.803 [0.762, 0.843] | +0.605 [+0.567, +0.644] | 194.4 | 0.992 | 1.000 |
| 40 | 101 | greedy, base model only | 0.631 [0.578, 0.682] | +0.433 [+0.382, +0.481] | 150.6 | 0.985 | 0.993 |
| 40 | 101 | correction only | 0.705 [0.653, 0.755] | +0.507 [+0.465, +0.550] | 158.2 | 0.990 | 0.990 |
| 40 | 101 | highest temperature | 0.502 [0.454, 0.548] | +0.304 [+0.269, +0.342] | 106.2 | 0.996 | 1.000 |

[//]: # (/table:e2_budgets)

The two surrogate strategies against each other, paired over the same drugs and the same resamples:

[//]: # (table:e2_greedy_ucb)

| Budget | Drugs | Recall, greedy minus UCB |
| --- | --- | --- |
| 5 | 124 | +0.004 [-0.001, +0.009] |
| 10 | 124 | -0.000 [-0.005, +0.005] |
| 20 | 123 | +0.001 [-0.004, +0.006] |
| 40 | 101 | +0.000 [-0.005, +0.005] |

[//]: # (/table:e2_greedy_ucb)

- Ranking (claim 4 holds). The median Spearman rho inside a drug is 0.755 over 124 drugs, and 0.742 of the drugs reach 0.5; the others form the left tail of the figure. The temperature alone gives a median of 0.404 and 0.347 of the drugs at 0.5, so the ensemble ranks on more than the trend with temperature. The ranking is better for drugs whose base models trained longer: the median is 0.677 for drugs whose base models trained 5 epochs or fewer on average, and 0.813 for the others.
- Search (claim 5 holds for greedy and for UCB at all three budgets). With 20 measurements, greedy finds 0.639 of the top 10 percent of a drug where random picks find 0.146, and random picks would need 115.6 measurements on average to reach that recall. The paired difference is +0.493 [+0.461, +0.528]; it is +0.312 with 10 measurements and +0.606 with 40. Greedy and UCB stay within 0.004 of each other, and their paired difference contains 0 at every budget (+0.004 [-0.001, +0.009] with 5 measurements and +0.001 [-0.004, +0.006] with 20), so the spread of the ensemble changes nothing here.
- Where the gain comes from. Picking the hottest candidates first reaches 0.383 with 20 measurements and 0.502 with 40. The online correction alone (no base model, a random first batch) reaches 0.498 and 0.705. Greedy with the base model only reaches 0.509 and 0.631. Greedy with both reaches 0.639 and 0.804: the prior from other drugs and the fit to the first measurements of the new drug add to each other, and a large part of the gain over random is the trend with temperature.
- The simulated random picks sit slightly below the exact baseline at every budget (the largest gap is -0.011 with 20 measurements). The exact value is the expectation, tested against brute-force enumeration, and the simulation has only 3 draws per drug.

The epoch rule of the base ensembles, as run (RMSE on validation drugs, protocol) and as added later (ranking inside validation drugs, exploratory):

[//]: # (table:e2_rules)

| Epochs chosen by | Mean epochs | Median Spearman rho inside a drug | Share of drugs with rho at least 0.5 |
| --- | --- | --- | --- |
| RMSE on validation drugs (protocol) | 11.5 | 0.755 [0.697, 0.805] | 0.742 |
| ranking inside validation drugs (exploratory) | 27.4 | 0.835 [0.807, 0.872] | 0.871 |

| Epochs chosen by | Strategy | Recall minus random, B=10 | B=20 | B=40 |
| --- | --- | --- | --- | --- |
| RMSE on validation drugs (protocol) | greedy | +0.312 [+0.272, +0.355] | +0.493 [+0.461, +0.528] | +0.606 [+0.569, +0.644] |
| RMSE on validation drugs (protocol) | UCB | +0.312 [+0.273, +0.354] | +0.492 [+0.459, +0.527] | +0.605 [+0.567, +0.644] |
| ranking inside validation drugs (exploratory) | greedy | +0.372 [+0.332, +0.416] | +0.524 [+0.487, +0.562] | +0.617 [+0.577, +0.655] |
| ranking inside validation drugs (exploratory) | UCB | +0.367 [+0.326, +0.409] | +0.518 [+0.482, +0.554] | +0.616 [+0.574, +0.653] |

[//]: # (/table:e2_rules)

The ranking rule trains longer (27.4 epochs on average against 11.5) and ranks better (median rho 0.835 against 0.755; 0.871 of the drugs reach 0.5 against 0.742). Greedy gains more at 10 measurements (+0.372 against +0.312), a little more at 20 (+0.524 against +0.493) and at 40 (+0.617 against +0.606). The rule was added after I had seen validation epochs (Changes to the protocol), so no verdict uses it.

### E3: label quality

[//]: # (table:e3_labels)

| Label quality | Value |
| --- | --- |
| rows | 27166 |
| rows that repeat another formulation | 9 |
| repeated formulations with different labels | 0 |
| same count if the short fraction lists are not repaired | 10 |
| pooled standard deviation inside repeated formulations | 0.000 |
| drugs with stereo marks in the structure, and drugs with counter-ions | 0 and 18 of 125 |
| drug pairs with one structure, stereo marks removed | 0 pairs, 0 rows |
| drug-split rows with such a twin in another fold, stereo marks removed | 0.000 ± 0.000 |
| drug pairs with one structure, stereo marks and counter-ions removed | 0 pairs, 0 rows |
| drug-split rows with such a twin in another fold, stereo marks and counter-ions removed | 0.000 ± 0.000 |
| scatter around a quadratic curve in temperature (SD) | 0.017 (3106 mixtures, 26998 rows) |
| share of the HGB squared error, random split, that the quadratic scatter could explain | 0.028 |
| share of the HGB squared error, by drug split, that the quadratic scatter could explain | 0.000 |

[//]: # (/table:e3_labels)

- Duplicates give no noise floor. After the repair of the short fraction lists, 9 rows repeat another formulation and all carry the same label (0.000). Without the repair, 10 repeated formulations would carry different labels, because misaligned fractions make different mixtures look equal.
- The scatter of the points of one mixture around a quadratic curve in temperature has an SD of 0.017. It could explain at most 0.028 of the squared error of HGB on the random split and 0.000 on new drugs, so label noise of this size is not what separates the splits.
- No drug has stereo marks in its structure (0 of 125) and 18 have counter-ions; no two drugs share a structure once the marks and the counter-ions are removed (0 pairs), so the drug split has no stereo twin across folds (0.000).

### Claims

[//]: # (table:claims)

| Claim | Evidence | Verdict |
| --- | --- | --- |
| 1. Random splits look better than what a new compound gets | RMSE shift +0.809, interval starts at +0.725, for HGB, the best model on the drug split; the interval is above 0 for 3 of 3 models; 0.997 of the random test rows have a twin | holds |
| 2. Published level on the random split reproduced | best per-fold MAE 0.074 (HGB), limit 0.13 | reproduced |
| 3. Published holdout level compatible | HGB MAE 0.299, published 0.33, tolerance 0.15 | compatible |
| 4. Ranking on a new drug is usable | median Spearman rho 0.755, threshold 0.5 | usable |
| 5. greedy saves measurements | B=10: +0.312 [+0.272, +0.355] saves; B=20: +0.493 [+0.461, +0.528] saves; B=40: +0.606 [+0.569, +0.644] saves | holds |
| 5. UCB saves measurements | B=10: +0.312 [+0.273, +0.354] saves; B=20: +0.492 [+0.459, +0.527] saves; B=40: +0.605 [+0.567, +0.644] saves | holds |

[//]: # (/table:claims)

### Compute and chosen settings

[//]: # (table:compute)

| Run | Fits | Seconds | Peak memory (MB) | Load average (min, mean, max) |
| --- | --- | --- | --- | --- |
| E1, one fold with all models | 60 | 1906 | 848 | 9.8, 18.4, 110.4 |
| E2, one base ensemble (leave one drug out) | 124 | 2430 | 541 | 5.7, 10.0, 31.9 |

| Seconds per fold | Mean | Maximum |
| --- | --- | --- |
| Deep Sets | 12.4 | 28.3 |
| HGB | 22.0 | 91.1 |
| ridge | 0.5 | 1.2 |
| E2 base ensemble | 19.6 | 30.6 |

[//]: # (/table:compute)

[//]: # (table:chosen)

| Split | Ridge alpha: folds | HGB leaf limit: folds | HGB iterations: mean, folds at the cap | Deep Sets weight decay: folds | Deep Sets epochs: mean, folds at the cap |
| --- | --- | --- | --- | --- | --- |
| random | 1: 15 | 63: 15 | 150.0, cap in 15 of 15 | 1e-05: 15 | 39.9, cap in 14 of 15 |
| by drug | 10000: 15 | 15: 10, 63: 5 | 64.1, cap in 2 of 15 | 0.001: 9, 1e-05: 6 | 15.7, cap in 2 of 15 |
| by solvent system | 1: 1, 10: 2, 100: 1, 1000: 4, 10000: 7 | 15: 2, 63: 13 | 140.7, cap in 7 of 15 | 0.001: 8, 1e-05: 7 | 28.7, cap in 1 of 15 |
| by drug and system | not used | 15: 7, 63: 8 | 147.5, cap in 7 of 15 | not used | not used |
| E2 base ensembles | not used | not used | not used | 1e-4 fixed | 11.5, cap in 18 of 372 |

[//]: # (/table:chosen)

Both runs shared a busy laptop (mean load average 18.4 in E1 and 10.0 in E2). The grid edges bind. On the random split HGB used all 150 iterations in 15 of 15 folds and Deep Sets trained the full 40 epochs in 14 of 15. On new drugs the ridge penalty was the largest of its grid in all 15 folds. The epochs chosen for the E2 base ensembles reached the cap in 18 of 372.

## What is in the repo

- `src/mixture_screening/`: the package. `data.py`, `features.py`, `splits.py`, `metrics.py` and `bootstrap.py` hold the table, the features, the split rules and the metrics with the bootstrap over drugs. `models.py` and `deepsets.py` hold the five predictors. `e1.py`, `e2.py`, `e3.py` and the matching `*_analysis.py` files hold the experiments, `campaigns.py` the strategies and the exact random baseline, `report.py` and `figures.py` the tables and figures of this README.
- `scripts/`: one script per step, each prints the path it wrote. `fetch_data.py` downloads the pinned files and checks their sha256.
- `results/`: the JSON files that this README cites, the three figures, and the base predictions of E2 (`e2_base.npz` for the protocol rule, `e2_base_rank.npz` for the exploratory rule).
- `tests/`: unit tests with hand-calculated expected values, and a toy run of the whole pipeline. They need no network. `test_readme.py` compares every table of this README with `scripts/report.py`, checks that each decimal in the Results section appears in a table, and matches the counts written in the Protocol and the Limits with `results/data_check.json` and `results/e2_campaigns.json`.
- `data/`: the downloaded files and the fold caches. Git ignores it.

## Reproduce

CPU only. The training runs peak at 848 MB (E1) and 541 MB (E2) of resident memory. From a checkout of the repository:

```
pip install -e ".[dev]"
python scripts/fetch_data.py --with-fold
python scripts/run_data_check.py
python scripts/run_e0.py
python scripts/run_e1.py
python scripts/run_e1_analysis.py
python scripts/run_e2_base.py
python scripts/run_e2_campaigns.py
python scripts/run_e3.py
python scripts/check_benchmark_fold.py
python scripts/make_figures.py
python scripts/report.py --update
pytest -q
```

Without an install, prefix each command with `PYTHONPATH=src`. `run_e1.py` and `run_e2_base.py` cache every finished fold under `data/cache`, so a stopped run resumes where it stopped. Every cache file is written next to its place under a temporary name that ends in `.part` and moved onto it in one step. A fold counts as finished only when its record and its predictions are both there and readable, so a fold that a kill cut short runs again, and a `.part` file left behind is read by nothing. `python scripts/run_e2_campaigns.py --from-results` reruns the campaigns from the committed base predictions without training anything. `python scripts/report.py` prints the tables of this README from `results/*.json`.

The files in `results/` were produced on macOS arm64 with Python 3.12.13, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, torch 2.16.0 (CPU build) and rdkit 2026.09.3. `pyproject.toml` gives lower bounds only, so other versions of these libraries can move the last decimals.

On Colab, use a CPU runtime and run the same commands in cells after `!pip install -q -e ".[dev]"`; the scripts need no GPU.

## Protocol

### Data

The table is the drug solubility task of CheMixHub (Rajaonson et al. 2025), pinned at commit `356c16b99e38b56a91b5219d33db410fc372d538` of `github.com/chemcognition-lab/chemixhub`: `processed_DrugSolubilityData.csv` and `compounds.csv` from `datasets/drug-solubility/processed_data`, checked by sha256 in `scripts/fetch_data.py`. The measurements were compiled from the literature by Bao et al. (2024). The data licence is CC BY 4.0 and the benchmark code is MIT (see the licence line at the end for the citation).

- A row is one formulation: one drug, one or two solvents with mole fractions that sum to 1, and one temperature. The label `y` is the column `value`. The source study calls it LogS with S in g/100 g; the unit column of the CSV says g/L and the CheMixHub paper writes ln(S). I did not find the base of the logarithm in the parts of these sources that I read, so errors are reported in the units of the column and are never converted.
- The id and fraction columns are text lists. A row whose fraction list is shorter than its id list lost a zero entry when the lists were built. For those rows both fractions are taken from the raw table of the same commit (`raw_data/DrugSolubilityData.csv`, columns `comp_1` and `comp_2`, divided by 100), and the data check compares the fractions of all other rows with the raw table position by position, so a pair in the other order counts as a difference. A row that lists one fraction is compared with the positive value of its raw row.
- The drug mole fraction column is 1.0 in every row and is not used. A solvent with zero fraction stays in the id list, so that a pure-solvent row stays inside its series, and carries zero weight.
- Solvent system: the sorted tuple of the listed solvent ids. Formulation key: drug, solvents with a positive fraction and their mole fractions (6 decimals), temperature (2 decimals).
- The data check (`results/data_check.json`) reports the rows whose mole fractions do not sum to 1 within 1e-6, the rows that list a compound twice, the rows with a short fraction list and the counts used below.

### Features

A formulation is described by the drug, the solvents with their mole fractions and the temperature.

- Drug: Morgan count fingerprint (radius 2, 1024 bits, RDKit) and five RDKit descriptors: MolLogP, TPSA, MolWt, NumHDonors, NumHAcceptors.
- Solvents: the mole-fraction-weighted mean of the solvent fingerprints and of the same five descriptors.
- Temperature and the number of solvents with a positive fraction.
- Fingerprint bits that are set in fewer than 3 of the training compounds of their role (drug or solvent) are dropped. The rule uses training rows only and no labels.

The features do not depend on the order of the solvents (a test shuffles it), and a two-solvent example is computed by hand in a test.

### Models

All models use these features; the Deep Sets network uses their per-component form.

| Model | What it predicts | Hyper-parameters chosen on the inner validation set |
| --- | --- | --- |
| global mean | mean of the training labels | none |
| drug mean | mean of the training labels of the drug; a drug that is not in the training rows gets the global mean | none |
| ridge | linear model on standardized features | alpha in 1, 10, 100, 1000, 10000 |
| HGB | scikit-learn `HistGradientBoostingRegressor`, learning rate 0.1, `l2_regularization` 1.0, `min_samples_leaf` 20 | `max_leaf_nodes` in 15, 63; number of iterations up to 150 |
| Deep Sets | ensemble of 5 networks | weight decay in 1e-5, 1e-3; number of epochs up to 40 |

Deep Sets network: a drug encoder and a solvent encoder, each Linear(input, 64), ReLU, Linear(64, 32). They act on the log1p fingerprint counts and the standardized descriptors of one compound. The solvent embedding is the sum over solvents of mole fraction times encoder output (the Zaheer et al. 2017 form). A head Linear(66, 64), ReLU, Linear(64, 1) takes the two embeddings, the standardized temperature and the standardized number of solvents. Training uses squared error on standardized labels, Adam with learning rate 0.002 and batch size 1024, and every member has its own initialization and its own shuffling. The prediction is the mean of the members and the uncertainty is their standard deviation (divisor n).

Hyper-parameters are chosen only inside the training part of a fold. An inner validation set is cut from it: 20 percent of the rows for the random split, whole groups adding up to about 20 percent of the rows for the grouped splits. The grid above is scored by RMSE on that set, and the chosen setting is refit on the whole training part.

### E0: what can be predicted at all

The variance of the label is split with the law of total variance into four parts, given as fractions of $\mathrm{Var}(y)$. The parts are: between drugs, between solvent systems of one drug, between compositions of one drug and solvent system, and within a mixture (temperature and repeated entries). A mixture is the finest group here, so the last part holds what changes with the temperature. A hand-made table with known parts checks the code in a test.

### E1: splits

- Random split by measurement, 5 folds.
- Split by drug: groups are drugs, so the test drugs are new.
- Split by solvent system: groups are solvent systems, so the test mixtures are new combinations of compounds that occur elsewhere.
- Check split by drug and solvent system together (the grouping used by the source study), HGB only, to compare with the holdout error that the source study reports.

Every split is repeated 3 times with seeds 0, 1 and 2, which change the fold assignment and the training randomness. For grouped splits the groups are shuffled with the seed and the shuffled list is cut into 5 parts with about equal row counts; a test asserts that no group occurs on both sides. Metrics on the pooled out-of-fold predictions of each repetition: RMSE, MAE, Spearman rho over all rows, and the mean over drugs of the Spearman rho inside a drug. Reported as the mean and standard deviation over the 3 repetitions. The per-fold MAE (mean and standard deviation over folds) is kept for the comparison with the published table.

Paired differences (drug minus random, solvent system minus random, and model against model) are averaged over the repetitions and get a 95 percent percentile interval from 1000 bootstrap resamples of the drugs (not of the rows). Spearman uses weighted mid-ranks, so the resample only changes the weights.

Two diagnostics of the random split: the share of test rows that have a training row with the same formulation key apart from the temperature, and the MAE of predicting such a row by the training row nearest in temperature.

### E2: screening campaigns

- Drugs with at least 30 measurements take part (the threshold is fixed here). Each one is held out entirely and the models are trained on the other drugs (leave one drug out).
- Candidates: the distinct formulation keys of the drug; a key that occurs more than once gets the mean of its labels. The label of a candidate is revealed when the candidate is chosen.
- Base model: 3 seeds of a 5-member Deep Sets ensemble, weight decay 1e-4 fixed in advance. The number of epochs is chosen per seed on whole validation drugs (10 percent of the training drugs), then the model is refit on all training drugs.
- Online correction, refit after every batch on the revealed candidates: the residual $y - \mu$ (the ensemble mean $\mu$) is regressed on the temperature, the mean solvent MolLogP and the mean solvent TPSA (standardized with the training rows) by ridge with penalty 1.0 and an unpenalized intercept, so the fitted residual at the mean of the features of the revealed candidates equals their mean residual. The uncertainty is not corrected.
- Strategies: random; surrogate greedy (highest corrected mean); surrogate upper confidence bound (corrected mean plus 1.0 times the ensemble standard deviation; the 1.0 is fixed here). Three controls that are not part of the claims: greedy with the uncorrected base model, the online correction alone (random first batch, prior mean 0), and the highest temperature first.
- Budgets 5, 10, 20 and 40 measurements, picked in batches of 5. A budget $B$ is evaluated only for drugs with at least $2B$ candidates, and the number of drugs is reported.
- Metrics after $B$ picks, with $N$ candidates and $K=\lceil 0.1N\rceil$: the best value found divided by the best value of the drug after a min-max scaling of the labels of the drug to [0, 1] (so 1 means the best candidate was found); the hit (at least one of the $K$ best candidates was picked); the recall of the $K$ best candidates. The $K$ best are taken by label, ties by row order.
- Exact random baseline: $P(\text{hit}) = 1 - \binom{N-K}{B}/\binom{N}{B}$ and $E[\text{recall}] = B/N$; the expected scaled best value follows from the order statistics of the labels. A test compares all three with brute-force enumeration on a tiny case. The random strategy is also simulated with the 3 seeds as a check.
- Equivalent random budget: $B_{eq} = \text{recall} \times N$, the number of random measurements with the same expected recall.
- Ranking trust: the Spearman rho inside the drug between the base ensemble mean and the labels of all candidates, before any label is revealed.
- Reported per strategy: the mean over drugs (each drug averaged over the 3 seeds) with a 95 percent bootstrap interval over drugs, and the paired difference to the exact random baseline with its interval.

### E3: label quality

- Duplicates: groups of rows with the same formulation key and different labels, the rows they touch, and the spread of the labels inside the groups.
- Stereochemistry: pairs of drugs whose structures are the same once stereo marks are removed, and the rows they touch. The same count after removing counter-ions.
- Noise floors: the pooled standard deviation inside duplicate groups, and the scatter of the points of one mixture around a quadratic curve in temperature (mixtures with at least 5 temperatures). The share of the model error that each floor could explain is its variance divided by the MSE of the model.

### Compute

CPU only, at most 1.2 GB resident per process, 4 torch threads, runs saved so that a stopped run resumes. Each timing is recorded with the load average of the machine.

## Method notes

Each claim below has its source, the form in which it is tested and what counts as a failure. The thresholds are my choices, fixed before the runs, and are not taken from a source. The two papers behind the claims are Rajaonson et al. (2025), CheMixHub: Datasets and Benchmarks for Chemical Mixture Property Prediction, and Bao et al. (2024), Towards the prediction of drug solubility in binary solvent mixtures at various temperatures using machine learning.

1. Random splits look better than what a new compound gets. The pinned dataset files carry no sentence about splits: the metadata file (`processed_data/croissant.json`) describes the columns and the licence, and the datasets README is generic. The nearest published statements are the reason that Bao et al. (2024) give for their grouped split, "to ensure that the same solute-binary solvent systems measured at different solvent ratios or temperatures were not repeated across the training and test sets", and the call of Rajaonson et al. (2025, Section 5) for "rigorous evaluation beyond simple random splits". Form tested: for every model except the constant ones, RMSE on the drug split minus RMSE on the random split, with the bootstrap interval over drugs. The claim holds for a model if the interval lies above 0. It fails for this study if the interval of the model with the lowest drug-split RMSE contains 0. The mechanism is supported if more than half of the random-split test rows have a training row with the same formulation key apart from the temperature.
2. Published numbers on the random split. Rajaonson et al. (2025, arXiv 2506.12231v2) report in Table 2 the MAE on 5-fold random splits (70/10/20 train, validation, test) of tuned models. Two rows of the drug solubility column could be read: 0.087 ± 0.006 (graph network with attention) and 0.065 ± 0.005 (graph network with Deep Sets), under the column header ln(S). The other rows of the table could not be read. The comparison is with my per-fold MAE on the random split. The setups differ (molecule encoders, tuning budget, 80 instead of 70 percent of the rows for training, my own folds, unknown logarithm base), so the comparison is of orders of magnitude. The published level is reproduced if the best of my models has a random-split MAE of at most 0.13, twice the smaller published value; otherwise I say that it is not reproduced.
3. Published holdout error on grouped data. Bao et al. (2024) report a mean absolute error of 0.33 in LogS on their holdout set, for LightGBM and XGBoost, with a 75/25 split grouped by drug and solvent system. The check split with HGB is compared with it. I call the two compatible if my MAE is within 0.15 of 0.33. Their features (MACCS keys, RDKit descriptors and melting points), tuning and single split differ from mine.
4. Ranking on a new drug. The ranking is called usable if the median over drugs of the within-drug Spearman rho of the base ensemble is at least 0.5. The threshold is a choice.
5. Surrogate-guided search saves measurements. For the greedy and the UCB strategy, at budgets 10, 20 and 40, the paired difference of the recall to the exact random recall $B/N$ with its interval over drugs. The strategy saves measurements at a budget if the interval lies above 0. The claim fails for a strategy if its interval contains 0 at budgets 20 and 40. The equivalent random budget says how many.

How strict the nesting is. Two steps that use no label are fitted on the whole training part of a fold, inner validation rows included: the fingerprint bit support (`fit_feature_space`) and the standardization of the Deep Sets inputs (`deepsets_inputs`). The ridge standardization and the label scaling use the fitting rows only, as does every fit during the inner selection. No row of the outer test fold, and no row of a held-out drug in E2, enters either step, and no label is read. The inner choice of the hyper-parameters and of the number of epochs therefore sees the descriptors and the bit counts of the inner validation rows, which is less strict than the rest of the nesting. The numbers reported on the test rows come from the refit on the whole training part and do not depend on it.

Method references that are used but not tested: Morgan fingerprints (Rogers and Hahn 2010, abstract read), the Deep Sets form (Zaheer et al. 2017, abstract read: the main theorem characterizes permutation invariant functions), and early-recognition metrics. Truchon and Bayly (2007, abstract read) show that the enrichment factor "is not sensitive to ranking performance before and after the cutoff"; the recall after $B$ picks used here has the same limit, because it ignores the order of the picks. The body of Truchon and Bayly (2007) was not read.

## Changes to the protocol

The protocol and the claims above were committed before any experiment ran, and every verdict in the Claims table is computed as written there, with the coding of claim 5 noted below. What changed or was added afterwards:

- Second epoch rule for the E2 base ensembles (exploratory). The protocol chooses the number of epochs on the validation drugs by RMSE. After I had looked at the campaign of one drug (fold 0) and at the epochs that the RMSE rule chose in the first 15 folds, I saw that the rule often picked a very early epoch, which I read as the validation RMSE being dominated by the offset between drugs rather than by the order inside a drug. I added a second rule, the epoch with the highest mean Spearman rho inside the validation drugs, and kept both sets of base predictions. Every verdict uses the RMSE rule; the ranking rule has its own table and carries no verdict. No test label entered either rule.
- Claim 5 is coded as "fails if the interval does not lie above 0 at both budgets 20 and 40". The Method notes say "contains 0". The two differ only when an interval lies entirely below 0, which counts as a failure here. All intervals are above 0, so the wording does not matter for the result.
- The standard deviations over the 3 repetitions use the divisor n - 1.
- The cap of 40 epochs of E1 also applies to the E2 base ensembles; the protocol text did not state a cap for E2.
- Analyses added after I had seen the results, none of which changes a verdict: the check of the published fold of the benchmark, the MAE of each model on the random-split rows with and without a training twin, the comparison of the two epoch rules and the median rho by number of epochs, the temperature-only control for the ranking (added after I saw the median rho of 0.755, to show how much of the ranking is the trend with temperature), the candidate counts, and the headline block.

## Limits

- One table from one compilation of the literature. The labels come from many sources with different methods, and the drug is the unit of independence: 125 drugs take part in E1, and the 124 of them with at least 30 measurements are held out one at a time in E2. The intervals therefore say nothing about drugs unlike these (new chemical classes, salts, very low or very high solubility).
- The models are plain: Morgan fingerprints with five descriptors, a ridge, a gradient-boosting model and a small Deep Sets network. The grids are small and their edges bind (the `chosen` table), so all models may be under-tuned, the random-split errors may be higher than these model families can reach, and the order of HGB and Deep Sets holds for these settings only.
- The campaigns are simulated on the formulations that were measured for a drug. A person chose to measure them, the pool has 30 to 684 candidates, and a real search would draw from a far larger space. The table has 3,208 mixtures and 27,157 formulations, so a mixture is measured at more than 8 temperatures on average, and the top 10 percent of a drug holds several temperatures of the same mixture: one good find counts more than once. The exact random baseline is computed on the same pool and is the fair comparison, and the temperature-only controls show how much of the gain is the trend with temperature.
- The online correction has three features and a fixed penalty. Other corrections, other acquisition rules and a model that is updated on the new drug were not tried. The three seeds of the base ensemble share the validation drugs, so the intervals do not include the choice of those drugs.
- The fingerprint bit support and the standardization of the Deep Sets inputs are fitted on the whole training part of a fold, which holds the inner validation rows (no label, no test row, no held-out drug). The inner choice of the hyper-parameters and of the epochs is that much less strict than the ridge standardization and the label scaling, which use the fitting rows only (Method notes).
- The base of the logarithm and the unit of the label are not settled by the sources I read, so errors are in the units of the column and the comparison with the published numbers is by order of magnitude.
- The noise floors come from repeated entries and from the scatter around a smooth curve in temperature; both are lower bounds on the disagreement between different sources.

## Licence and sources

The code is under the Apache License 2.0 (`LICENSE`). The data belong to their authors: CheMixHub (code MIT, data CC BY 4.0), which uses the compilation of Bao et al. (2024). Downloaded files are not part of this repository.

- Rajaonson et al. (2025). CheMixHub: Datasets and Benchmarks for Chemical Mixture Property Prediction. NeurIPS 2025 Datasets and Benchmarks track, arXiv 2506.12231.
- Bao, Tom, Cheng, Watchorn, Aspuru-Guzik and Allen (2024). Towards the prediction of drug solubility in binary solvent mixtures at various temperatures using machine learning. Journal of Cheminformatics 16:117, doi 10.1186/s13321-024-00911-3.
- Zaheer, Kottur, Ravanbakhsh, Poczos, Salakhutdinov and Smola (2017). Deep Sets. Advances in Neural Information Processing Systems 30.
- Rogers and Hahn (2010). Extended-connectivity fingerprints. Journal of Chemical Information and Modeling 50:742.
- Truchon and Bayly (2007). Evaluating virtual screening methods: good and bad metrics for the early recognition problem. Journal of Chemical Information and Modeling 47:488.
