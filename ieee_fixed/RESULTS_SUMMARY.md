# Fixed experiments for the IEEE paper: results summary

All numbers come from the leak-free protocol below. They are the mean ± std over seeds: 3 seeds for C-MAPSS and 5 for IMS.

## What changed and why

| Earlier problem | Fix |
|---|---|
| Overlapping windows were split at random, which leaked test data into training | The source data is split by engine (80/20), and targets are scored on the official C-MAPSS test sets (last window of each engine, labels from `RUL_FDxxx.txt`) |
| RUL was not capped | RUL is piecewise-linear and capped at 125, and results are reported as RMSE, MAE and the PHM08 score |
| Naval/IMS RUL was set to 0, the Naval label was built from input features, and every IMS window was labelled "healthy" | Naval is dropped. IMS uses the 4 run-to-failure bearings with RUL = remaining % of the run, and no input is derived from a label |
| Each dataset had its own columns, with the rest filled by a median | Domains share the same 14 sensors (C-MAPSS) or the same 9 vibration features (IMS) |
| Target labels were used in training | Training is unsupervised: target training data is unlabelled, and models are selected on source validation engines only |
| Only LSTM/GRU baselines, with a single run | Source-only, ADDA, Deep CORAL, MMD and DANN, plus an in-domain reference, several seeds and ablations |

**Model** (the same backbone for every method):
- 2×Conv1D(32), then a 2-layer GRU(64), giving a 64-d feature.
- Two heads on that feature: RUL, and a 3-class health stage (healthy >100, degraded 31-100, critical ≤30 cycles).
- Window 30, stride 2, Adam 1e-3, 20 epochs, batch 256.
- Inputs are z-scored per operating condition. Conditions come from KMeans on the 3 operating settings, fitted on each domain's own unlabelled training data. Inputs are then smoothed with a causal EWMA.

## Table 1. C-MAPSS cross-condition RUL, target test RMSE (lower is better)

| Transfer    | Source-only   | ADDA          | Deep CORAL       | MMD              | DANN             |
|:------------|:--------------|:--------------|:-----------------|:-----------------|:-----------------|
| FD001→FD002 | 21.71 ± 1.21  | 25.99 ± 5.14  | 19.68 ± 0.95     | **17.24 ± 0.81** | 18.41 ± 0.93     |
| FD001→FD003 | 24.08 ± 4.36  | 40.54 ± 4.36  | **17.99 ± 0.84** | 19.05 ± 0.56     | 19.32 ± 0.87     |
| FD001→FD004 | 27.15 ± 1.51  | 30.25 ± 3.27  | **23.72 ± 0.84** | 26.94 ± 5.14     | 26.32 ± 3.92     |
| FD002→FD001 | 14.37 ± 0.85  | 20.06 ± 0.33  | 14.03 ± 0.82     | **13.75 ± 0.57** | 14.17 ± 1.19     |
| FD002→FD003 | 30.89 ± 3.68  | 37.11 ± 12.14 | 26.55 ± 8.90     | 21.78 ± 0.56     | **21.68 ± 2.26** |
| FD002→FD004 | 28.93 ± 3.14  | 40.35 ± 1.64  | 24.58 ± 6.73     | **22.53 ± 1.11** | 26.62 ± 7.45     |
| FD003→FD001 | 18.86 ± 1.09  | 23.72 ± 7.09  | 17.75 ± 1.17     | **17.30 ± 0.45** | 17.56 ± 1.28     |
| FD003→FD002 | 27.93 ± 3.14  | 29.64 ± 7.78  | 29.33 ± 1.38     | **26.95 ± 2.34** | 27.87 ± 1.94     |
| FD003→FD004 | 23.54 ± 0.37  | 29.15 ± 3.96  | 23.75 ± 0.34     | **20.71 ± 1.12** | 22.49 ± 2.11     |
| FD004→FD001 | 21.07 ± 0.48  | 25.13 ± 5.60  | 20.30 ± 0.12     | 19.94 ± 0.79     | **18.85 ± 0.82** |
| FD004→FD002 | 18.60 ± 0.61  | 21.41 ± 1.40  | 18.23 ± 0.89     | 19.06 ± 1.08     | **17.73 ± 0.46** |
| FD004→FD003 | 14.66 ± 1.57  | 22.50 ± 5.45  | 14.61 ± 0.90     | **13.79 ± 1.23** | 14.99 ± 1.17     |

Average over the 12 transfers:

| Method      | RMSE | MAE | PHM score (median) | Health acc | Health macro-F1 | Domain acc* |
|:------------|-----:|----:|------:|------:|------:|------:|
| Source-only | 22.65 | 17.05 | 3669 | 0.694 | 0.692 | 0.687 |
| ADDA        | 28.82 | 21.77 | 10184 | 0.622 | 0.615 | 0.682 |
| Deep CORAL  | 20.88 | 15.53 | 2096 | 0.720 | 0.730 | 0.683 |
| MMD         | **19.92** | **14.50** | 1720 | **0.737** | **0.752** | 0.598 |
| DANN        | 20.50 | 15.47 | **1466** | 0.732 | 0.746 | 0.699 |

*Domain acc is the 5-fold logistic-regression accuracy at telling source features from target features, where 0.5 means fully aligned. The earlier notebook scored 0.998.

In-domain reference (train and test on the same subset): RMSE is 14.27 on FD001, 15.57 on FD002, 14.96 on FD003 and 16.31 on FD004. These fall in the usual published range for CNN/GRU models.

## Table 2. Ablations (DANN on FD001→FD002, FD001→FD004 and FD003→FD001; 3 seeds)

| Variant | RMSE | PHM score (median) | Health macro-F1 |
|:--|--:|--:|--:|
| DANN (full) | 20.76 | 2911 | 0.710 |
| without health-stage head | 24.27 | 5570 | 0.164 |
| DA weight 0.3 | 20.43 | 2748 | 0.703 |
| DA weight 3 | 24.62 | 2048 | 0.660 |
| without per-condition normalisation | 46.30 | 128780 | 0.374 |
| Source-only | 22.57 | 4396 | 0.652 |
| Source-only without per-condition normalisation | 39.06 | 160396 | 0.393 |

## Table 3. IMS bearings, cross-test transfer (RMSE of remaining life in % of run, 5 seeds)

| Source → Target       | Source-only   | Deep CORAL       | MMD           | DANN             |
|:----------------------|:--------------|:-----------------|:--------------|:-----------------|
| T1B3+T1B4 → T2B1      | 21.03 ± 1.34  | 16.97 ± 1.73     | 26.18 ± 1.30  | **16.60 ± 3.34** |
| T1B3+T1B4 → T3B3      | 31.62 ± 4.20  | **17.40 ± 2.35** | 30.54 ± 12.07 | 21.03 ± 1.45     |
| T1B3+T1B4+T2B1 → T3B3 | 32.60 ± 1.62  | 35.70 ± 2.13     | 29.23 ± 13.04 | **19.37 ± 3.30** |
| T1B3+T1B4+T3B3 → T2B1 | 21.52 ± 1.19  | 22.50 ± 2.38     | 18.24 ± 0.48  | **17.29 ± 1.68** |
| T2B1 → T1B3           | 32.87 ± 3.63  | 29.39 ± 2.46     | 24.53 ± 2.97  | **23.80 ± 2.51** |
| **Average**           | 27.93         | 24.39            | 25.74         | **19.62**        |

The IMS experiment is transductive: the target bearing's unlabelled signal is used for adaptation, and that same bearing is then scored. Each input is normalised by the first 10% of its own run, which is assumed to be healthy. Only 4 run-to-failure bearings exist, so treat this as a secondary case study.

## What the results support (and what they don't)

- **Unsupervised adaptation clearly helps.** MMD, DANN and CORAL cut the average target RMSE from 22.6 to about 20, and DANN lowers the median PHM score from 3669 to 1466, a cut of about 60%.
- **DANN is not the single best method on C-MAPSS.** On RMSE, MMD wins 7 of 12 transfers, DANN wins 3 and CORAL 2. DANN has the best PHM score.
- **On IMS, DANN is best on average:** 19.6 RMSE against 27.9 for source-only.
- **Normalisation and the health head matter most.** In the ablations, per-condition normalisation and the multi-task health head are the two biggest contributors.
- **ADDA was unstable with these settings.** Report it honestly, or tune it before submission.
- **The features are only partly aligned.** Domain accuracy is about 0.6 to 0.7, not 0.5.

## Files
- `capstone_fixed_DA_RUL.ipynb`: a Kaggle-ready notebook that reproduces everything (PyTorch; runs can be resumed).
- `code/`: the same scripts as standalone files.
- `results/`: raw per-run results (JSON lines).
- `tables/`: CSV tables.
- `figures/`: t-SNE and predicted-vs-true RUL plots for FD001→FD002.
