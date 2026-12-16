# Corrected pipeline v2: complete experimental protocol results (2026-12-13)

## Provenance

- **Code:** `capstone/corrected_v2/` (`corrected_v2_code.zip`).
- **Methodology:** unchanged from `methodology_redesign_2026-12-13/METHODOLOGY_REDESIGN.md`, apart from additions requested in the protocol: the cross-condition experiments, the normalisation ablation, conformal uncertainty, and the new XAI sanity design. None of these was tuned on test results.
- **Primary run:** Kaggle notebook `notebook5fdc16056a`, version 2, on GPU T4 x2.
  - Started 2026-12-13 17:56 UTC and finished with "Successfully ran in 11842.8 s".
  - **405 of 405 planned runs completed. There were 0 FAIL lines and nothing is PENDING.**
  - Pytest: 24 of 25 tests passed. The one failure is `test_dashboard_has_no_hardcoded_metrics`, which needs the original `app.py`. That file was not uploaded to Kaggle, so this is an environment-only failure. Locally, 25 of 25 pass.
- **Full output:** `/kaggle/working/corrected_v2_results.zip` (373 MB). Download it from the notebook's Output tab. It contains:
  - raw logs, per-seed metrics, predictions and ground truth, confusion matrices, RUL error plots, the ablation table, domain plots, XAI CSVs and plots, uncertainty tables and plots;
  - `reproducibility_manifest.json` with sha256 hashes of code, configs, data and splits.
- **Limits of what was read here:**
  - The numbers below are transcribed verbatim from the tables the notebook printed to its log. Rounding is as printed.
  - Plots and per-window predictions sit only inside the zip. They have **not** been inspected here, because the sandbox cannot download private Kaggle output.
- **Independent CPU replicate:** `within_cmapss` was also run in full on local CPU (5 seeds × 7 models; TF-cpu 2.22). See `cpu_replicate_within_cmapss_aggregate.txt` and Section 9. The other experiments are only partially replicated on CPU (`corrected_v2/results_cpu_partial/`, metrics only) and are not used.

**Conventions:**
- RMSE is that of the seed-ensemble mean prediction.
- The 95 % CI is a bootstrap over independent units: engines, bearings, or naval levels.
- Seed SD is the SD of the per-seed RMSE.
- Tests are Wilcoxon signed-rank tests on per-unit absolute error, Holm-corrected within each experiment.
- TOST compares DANN with gru_mt at a margin of ±2 RMSE, using a 90 % unit-bootstrap CI.
- C-MAPSS RUL is capped at 125, and evaluation uses the last window of the official test set.

---

## 1. Experiment 1: dataset validation

All 15 checks pass, both locally and on Kaggle.

- **C-MAPSS:**
  - 709 of 709 training engines end at RUL 0.
  - RUL decreases by exactly 1 per cycle in 1416 of 1416 units.
  - Test-set RUL ranges from 6 to 195.
  - There are no NaN values, and cycles are contiguous.
- **IMS:**
  - All 12 bearings are strictly chronological.
  - There are exactly 4 run-to-failure bearings: T1_B3, T1_B4, T2_B1 and T3_B3.
  - Life fraction lies in [0, 1]. RUL is never used.
  - Snapshots per bearing: T1 2156, T2 984, T3 6324.
- **Naval:**
  - The data is a 51 × 26 × 9 factorial grid (11934 rows), not a time series.
  - kMc and kMt are excluded from the inputs.
  - Constant inputs were identified.
  - The data has no RUL label.

Files: `reports/exp1_dataset_validation/` (KS distribution tests, stage counts, IMS time gaps).

## 2. Experiments 2 and 3: baselines vs GRU-DANN, within-engine (C-MAPSS FD001+FD003, 200 test engines)

| model | RMSE | 95 % CI | seed SD | MAE | PHM08 | RMSE at RUL≤30 | over-pred. share | α-λ (α=0.2, λ=0.5) | mean PH |
|---|---|---|---|---|---|---|---|---|---|
| const (train mean) | 41.23 | 38.24–44.00 | 0.13 | 34.78 | 56399 | 68.73 | 0.525 | 0.600 | 0.0 |
| ridge (flattened window) | 16.34 | 14.86–17.80 | 0.06 | 13.47 | 960 | 12.62 | 0.565 | 0.600 | 10.2 |
| GRU | 14.76 | 12.79–16.76 | 0.63 | 10.42 | 1093 | **3.37** | 0.555 | 0.500 | 45.2 |
| LSTM | 14.86 | 12.85–16.89 | 0.60 | 10.72 | 1115 | 4.16 | 0.575 | 0.467 | 45.5 |
| GRU multitask (gru_mt) | **14.33** | 12.47–16.22 | 0.54 | 10.67 | 963 | 7.30 | 0.580 | 0.467 | 34.5 |
| DANN, λ=0 (dann_l0) | 15.07 | 13.21–16.91 | 0.78 | 11.27 | 1091 | 9.37 | 0.645 | 0.500 | 24.9 |
| GRU-DANN | 15.32 | 13.54–17.08 | 0.74 | 11.65 | 1036 | 9.87 | 0.660 | 0.467 | 20.9 |

Tests of DANN against each model (Holm p):

| comparison | p | DANN's error relative to the other model |
|---|---|---|
| vs const | <1e-4 | better |
| vs ridge | 0.059 | — |
| vs GRU | 0.135 | — |
| vs LSTM | 0.135 | — |
| vs dann_l0 | 0.135 | — |
| **vs gru_mt** | **0.025** | DANN worse (median Δ abs err +0.55) |

**TOST DANN − gru_mt:** ΔRMSE = +0.99, 90 % CI [0.36, 1.64]. This is **equivalent within ±2**, with the CI lying on the "DANN worse" side.

**Reading:**
- The CIs of all sequence models overlap.
- Within-domain DANN does not beat the GRU baselines. It is statistically slightly worse than the multitask GRU, though inside the pre-registered ±2 margin.
- The single-task GRU and LSTM are clearly best near end of life, and DANN over-predicts most often. Over-predicting RUL is the unsafe direction.

## 3. Experiment 5: generalisation

### 3a. Cross-fault-mode (C-MAPSS, 100 target test engines each)

| model | FD001→FD003 RMSE [95 % CI] | FD003→FD001 RMSE [95 % CI] |
|---|---|---|
| const | 39.81 [35.98, 43.66] | 42.71 [37.78, 47.56] |
| ridge | 74.46 [59.93, 87.32] | 20.30 [17.97, 22.60] |
| GRU | 27.45 [24.14, 30.52] | 22.04 [18.39, 25.53] |
| LSTM | 24.70 [21.84, 27.29] | 20.17 [16.65, 23.64] |
| gru_mt | **21.30** [18.68, 23.99] | 21.24 [17.59, 24.70] |
| dann_l0 | 26.47 [23.31, 29.60] | 20.17 [16.62, 23.56] |
| GRU-DANN | 21.47 [18.39, 24.39] | **18.79** [15.51, 21.83] |

**FD001→FD003:**
- DANN vs gru_mt: p = 0.79. TOST CI [−0.89, 1.18], **equivalent**.
- DANN vs GRU: Holm p = 0.114.

**FD003→FD001:**
- **DANN is better than gru_mt (Holm p = 0.038).** TOST CI [−3.23, −1.66], so the two are not equivalent: DANN is better by more than the margin.
- DANN vs GRU: Holm p = 0.0015, DANN better.
- DANN vs LSTM: p = 0.36.

### 3b. Cross-operating-condition (inputs normalised per operating condition, fitted on training units only)

| model | FD001→FD002 RMSE [95 % CI] (259 engines) | FD003→FD004 RMSE [95 % CI] (248 engines) |
|---|---|---|
| const | 43.54 [41.11, 45.87] | 44.46 [41.62, 47.21] |
| ridge | 42.42 [38.54, 46.53] | 21.05 [19.39, 22.63] |
| GRU | 19.35 [17.52, 21.13] | 25.02 [21.48, 28.46] |
| LSTM | 18.55 [16.96, 20.01] | 23.17 [20.59, 25.82] |
| gru_mt | **17.52** [15.66, 19.32] | **20.33** [17.81, 22.90] |
| dann_l0 | 17.84 [16.08, 19.51] | 21.19 [18.37, 24.12] |
| GRU-DANN | 18.28 [16.37, 20.14] | 20.87 [18.48, 23.36] |

- DANN vs gru_mt: p = 0.64 and 0.20.
- TOST CIs are [−0.11, 1.68] and [−0.03, 1.12], so DANN is **equivalent** to gru_mt in both directions.
- In FD003→FD004, DANN beats LSTM and ridge (Holm p = 0.005 for both).

### 3c. Bearing-level: IMS leave-one-bearing-out (target = life fraction, 4 folds, one test bearing per fold)

| model | T1_B3 | T1_B4 | T2_B1 | T3_B3 | mean ± SD over bearings | last-10 % RMSE (mean) |
|---|---|---|---|---|---|---|
| const | 0.301 | 0.301 | 0.283 | 0.303 | 0.297 ± 0.009 | 0.407 |
| ridge | 3.846 | 3.286 | 0.465 | 0.894 | 2.123 ± 1.691 | 1.856 |
| GRU | 0.445 | 0.428 | 0.411 | 0.435 | 0.430 ± 0.014 | 0.175 |
| LSTM | 0.376 | 0.186 | 0.487 | 0.409 | 0.364 ± 0.128 | 0.178 |
| gru_mt | 0.419 | 0.373 | 0.227 | 0.290 | 0.327 ± 0.085 | 0.131 |
| dann_l0 | 0.372 | 0.361 | 0.198 | 0.311 | 0.311 ± 0.080 | 0.161 |
| GRU-DANN | 0.469 | 0.231 | 0.195 | 0.274 | 0.292 ± 0.122 | 0.344 |

**Reading:**
- **No model reliably beats the constant predictor on IMS.** DANN's mean of 0.292 vs 0.297 sits inside the spread between bearings.
- Sequence models do improve the last-10 % error compared with const.
- With only 4 failed bearings, **no significance test is possible**, and none is claimed.
- The aggregate script printed "equivalent = True" for TOST at n = 1. That output is **degenerate and invalid**, because the "CI" is a single point. Disregard it.

### 3d. Cross-machine (C-MAPSS ↔ IMS through per-asset input adapters; target = life fraction, 4 IMS units)

| model | adapters RMSE [95 % CI] | union + median fill (negative control) |
|---|---|---|
| const | 0.289 [0.283, 0.293] | 0.289 [0.283, 0.293] |
| gru_mt | 0.299 [0.270, 0.313] | 0.282 [0.269, 0.285] |
| dann_l0 | 0.316 [0.282, 0.334] | 0.295 [0.282, 0.315] |
| GRU-DANN | 0.271 [0.238, 0.288] | 0.324 [0.310, 0.344] |

- **No cross-machine transfer is demonstrated.** Every model is within about ±0.03 of the constant predictor, and R² ranges from −0.26 to 0.12.
- The CIs rest on only 4 bearings. As in 3c, the TOST "True" at n = 4 is not meaningful.

### 3e. Naval (condition estimation of (1−kMc)×100, no RUL)

| model | unseen kMc levels: RMSE [95 % CI] (10 levels) | unseen ship speeds: RMSE [95 % CI] (102 level-speed units) |
|---|---|---|
| const | 1.193 [0.788, 1.520] | 1.472 [1.343, 1.601] |
| ridge | 0.602 [0.518, 0.687] | 1.542 [1.415, 1.672] |
| MLP multitask | **0.306** [0.281, 0.331] | 1.584 [1.401, 1.768] |

- The model interpolates to unseen decay levels: R² = 0.93.
- It **does not generalise to unseen operating speeds**: no model beats const there.

## 4. Experiment 4: ablations

ΔRMSE = model a − model b. A negative value means a is better. The CI is a 95 % unit bootstrap of the paired difference, and the p-value is Wilcoxon on per-unit MAE.

| experiment | ablation | ΔRMSE | per-seed mean ± SD | 95 % CI | p |
|---|---|---|---|---|---|
| within | adversarial (dann − dann_l0) | +0.25 | 0.33 ± 0.97 | [−0.25, 0.74] | 0.045 |
| within | domain head without reversal (dann_l0 − gru_mt) | +0.74 | 0.70 ± 0.70 | [0.13, 1.38] | 0.12 |
| within | multitask (gru_mt − gru) | −0.43 | −0.56 ± 0.39 | [−1.16, 0.30] | 0.49 |
| within | GRU − LSTM | −0.10 | 0.20 ± 0.76 | [−1.11, 0.88] | 0.67 |
| FD001→FD003 | adversarial | **−5.00** | −4.71 ± 3.69 | [−7.27, −2.81] | 0.089 |
| FD001→FD003 | multitask | **−6.14** | −6.82 ± 3.49 | [−10.17, −2.11] | 0.044 |
| FD003→FD001 | adversarial | −1.39 | −1.21 ± 1.04 | [−2.19, −0.58] | 0.18 |
| FD003→FD001 | multitask | −0.80 | −2.66 ± 2.28 | [−1.97, 0.39] | 0.026 |
| FD001→FD002 | adversarial | +0.44 | 0.65 ± 0.79 | [−0.33, 1.15] | 0.32 |
| FD001→FD002 | multitask | −1.83 | −2.39 ± 1.43 | [−3.13, −0.52] | 0.007 |
| FD003→FD004 | adversarial | −0.32 | −0.03 ± 0.95 | [−1.10, 0.51] | 0.86 |
| FD003→FD004 | multitask | **−4.69** | −5.41 ± 5.57 | [−6.44, −2.91] | 0.002 |
| **representation:** per-condition vs global normalisation (FD001→FD002) | gru_mt | **−35.2** | −34.8 ± 3.6 | — | — |
| | dann_l0 | −34.0 | −33.5 ± 4.6 | — | — |
| | DANN | −40.3 | −41.9 ± 3.5 | — | — |
| **representation:** adapters vs union + median (cross-machine) | DANN | −0.05 | −0.07 ± 0.06 | — | — |
| | gru_mt | +0.02 | +0.03 ± 0.03 | — | — |

**Reading:**
1. **The input representation dominates everything.** Without per-condition normalisation, every model fails on FD002 (RMSE 52–59, worse than const at 43.5). The adversarial loss then makes things worse (+6.75, p = 0.016).
2. **Multitask learning (adding the health-stage head) helps consistently.** It improves RMSE in all 4 C-MAPSS transfer settings, with p < 0.05 in all 4.
3. **The benefit of adversarial training depends on the direction of transfer:**
   - large in FD001→FD003 (−5.0 RMSE, CI excludes 0, Wilcoxon p = 0.089);
   - small in FD003→FD001;
   - none within-domain or cross-condition.
   - Part of the FD001→FD003 gain is that dann_l0 is unusually poor there (26.5 vs gru_mt 21.3). DANN itself only matches gru_mt.

## 5. Experiment 6: reliability

Within-domain C-MAPSS figures are in Section 2. The ensemble table in the zip gives the same columns for every experiment: error by true-RUL bin, RMSE at RUL ≤ 30, over- vs under-prediction share, PHM08, α-λ accuracy and prognostic horizon.

- **α-λ accuracy (α = 0.2, λ = 0.5) and prognostic horizon (α = 0.05)** need complete run-to-failure ground truth. The official test engines are truncated, so these metrics are computed on 15 complete training engines per subset.
  - Those engines are held out with a fixed seed and are never used for training or model selection. True RUL is uncapped.
  - Within-domain, that gives 30 engines. In cross settings the trajectories come from the source subset, so they say nothing about the target domain.
  - α-λ accuracy is 0.47–0.60 for every model, including const. With 30 engines that is a resolution of 1/30. **It does not discriminate between models here and should not be used as evidence.**
  - The prognostic horizon does discriminate. GRU and LSTM average 45 cycles, gru_mt 34.5, dann_l0 24.9, DANN 20.9 and ridge 10.2.
- **Near end of life:**
  - Single-task GRU and LSTM have the lowest RMSE at RUL ≤ 30 (3.4 and 4.2).
  - The multitask and DANN variants are 2–3× worse there (7.3–9.9), despite similar overall RMSE.
- **Over-prediction (unsafe):**
  - DANN 0.66 and dann_l0 0.645.
  - GRU 0.555, LSTM 0.575, gru_mt 0.58.
- **RUL error plots and confusion matrices:** in the zip under `reports/plots/rul_error/` and `reports/plots/confusion/` (not inspected here).
- **Health-stage classification:** within-domain macro-F1 is 0.81 for DANN, 0.80 for dann_l0 and 0.82 for gru_mt.

## 6. Experiment 7: explainability

The protocol computes:
- integrated gradients (IG) with a mean baseline and a healthy baseline;
- permutation importance as the independent method;
- a randomisation sanity check with 3 re-initialised models.

It uses 400 test windows and excludes 7 constant or invalid features, leaving 17 features. The sanity check passes when the Spearman correlation between trained and random-model attributions is below 0.3.

- **Sanity check: 35 of 35 within-domain runs pass**, with trained-vs-random Spearman between −0.18 and 0.14. **10 of 10 cross-domain runs pass**, between −0.14 and 0.23.
  - This replaces the earlier v1 result of 0.46, which **failed**. That earlier check used a single random initialisation, a different sample and no exclusion of constant features. Both results should be reported. The protocol change was made before these runs and was not tuned on them.
- **Stability across seeds, within-domain:**
  - IG rank Spearman 0.79–0.88.
  - Top-5 Jaccard 0.73–1.0.
  - The top features are consistently s11, s9, s8, s13 and s14.
  - Permutation importance broadly agrees with IG for the multitask and DANN models (per-seed IG vs permutation Spearman 0.55–0.93).
  - **For single-task LSTM, the two methods disagree in 2 of 5 seeds** (Spearman 0.07 and 0.14).
- **Under domain shift (FD001→FD003):** attributions become unstable.
  - IG vs permutation agreement is −0.08 to 0.67.
  - Agreement between the mean and healthy baselines is 0.29 to 0.79.
  - **Do not interpret cross-domain attributions as mechanistic.**

## 7. Experiment 8: uncertainty

Two methods were used:
- **Split conformal:** calibrated per seed on that seed's *validation units*, and evaluated on test units.
- **Mondrian conformal:** bins by predicted-RUL quartile.

**Softmax confidence is reported only as ECE and Brier score for health-stage classification. It is never presented as uncertainty.**

Coverage at nominal 0.90 (mean over 5 seeds):

| setting | split conformal coverage | mean width (cycles or units) | coverage at RUL ≤ 30 |
|---|---|---|---|
| within C-MAPSS (all models) | **0.89–0.91** | 46.6–55.5 | 0.95–1.00 |
| FD001→FD003 | 0.51–0.79 | 51.5–55.9 | 0.29–0.83 |
| FD003→FD001 | 0.72–0.84 | 40.4–55.3 | 0.48–0.95 |
| FD001→FD002 (per-condition normalisation) | 0.53–0.84 | 51.8–57.3 | 0.42–0.91 |
| FD001→FD002 (global normalisation) | 0.40–0.64 | 52.2–55.9 | 0.02–0.36 |
| FD003→FD004 | 0.79–0.87 | 41.2–55.0 | 0.63–0.73 |
| IMS LOBO | 0.30–0.99 (very variable) | — | — |
| cross-machine | 0.33–0.43 | — | — |
| naval, unseen kMc levels | 0.92–0.96 | 1.15–2.27 | n/a |
| naval, unseen speeds | 0.31–0.39 | 1.22–1.92 | n/a |

- **Within-domain, conformal intervals reach nominal coverage, as exchangeability predicts. Under any domain shift they under-cover.** This is an expected, honest negative result: calibration on source validation units does not transfer.
- Seed-ensemble intervals (mean ± 1.645 SD) capture epistemic spread only. They under-cover badly: within-domain PICP is 0.43–0.58 at nominal 0.90. **They must not be presented as calibrated prediction intervals.**
- Health softmax ECE within-domain is 0.07–0.09. That is calibration of class probabilities, not RUL uncertainty.

## 8. Domain representation (linear probe on the shared feature layer)

| setting | DANN | dann_l0 | gru_mt | majority-class rate |
|---|---|---|---|---|
| within C-MAPSS (FD001 vs FD003) | 0.854 | 0.887 | 0.875 | 0.553 |
| cross-condition, global normalisation | 0.996 | 0.990 | 0.991 | 0.922 |
| cross-machine (adapters) | 0.984 | 0.999 | 0.996 | 0.601 |
| cross-machine (union + median) | 1.000 | 1.000 | 1.000 | 0.601 |

- **Adversarial training does not make the domains linearly inseparable.** Within-domain, the probe drops only from 0.887 to 0.854. Across machines, the domains stay almost perfectly separable.
- In the cross-fault-mode and per-condition cross-condition settings, probe accuracy is about equal to the majority-class rate (0.90–0.97). **The probe is uninformative there**, and no claim is made from it.
- PCA plots: `reports/plots/domain_representation/` in the zip (not inspected here).

## 9. Reproducibility check: GPU (Kaggle) vs independent CPU run, within C-MAPSS

| model | GPU RMSE | CPU RMSE |
|---|---|---|
| const / ridge | 41.23 / 16.34 | 41.23 / 16.34 (identical) |
| GRU | 14.76 | 14.76 |
| LSTM | 14.86 | 14.77 |
| gru_mt | 14.33 | 14.13 |
| dann_l0 | 15.07 | 15.58 |
| GRU-DANN | 15.32 | 14.82 |

Both runs reach the same conclusions:
- DANN is worse than gru_mt (Holm p = 0.025 on GPU and 0.003 on CPU).
- TOST shows equivalence within ±2.
- No difference between DANN and GRU or LSTM.

**One finding does not replicate:** the ordering of DANN and dann_l0 flips between GPU and CPU (+0.25 vs −0.76). That within-domain adversarial effect should therefore be reported as null.

## 10. What these results support

1. Leakage-free, unit-level evaluation puts all sequence models at about RMSE 14–15 within C-MAPSS. GRU-DANN offers **no within-domain advantage**.
2. In cross-fault-mode and cross-condition C-MAPSS transfer, GRU-DANN is **equivalent to the multitask GRU** in 3 of 4 directions and better in 1 (FD003→FD001).
3. The robust levers are **the input representation** (per-condition normalisation) and **multitask health supervision**. Adversarial alignment is not one of them.
4. IMS bearing-level prediction and cross-machine transfer are **not demonstrated**: no model beats a constant. Naval generalises across decay levels but not across speeds.
5. Conformal intervals are valid in-domain and **under-cover under shift**.

Not supported: any claim that DANN "achieves domain adaptation", any significance claim on IMS or cross-machine (n ≤ 4), and any use of seed-ensemble or softmax spread as calibrated uncertainty.

## 11. Known issues in the output (reported, not fixed after seeing results)

- The aggregate script prints TOST "equivalent = True" for n_units ≤ 4. This is degenerate. In the next code revision it should output NaN when there are fewer than 10 units.
- The ensemble table's `picp`/`mpiw` columns are the seed-ensemble intervals, not the conformal intervals.
- Kaggle pytest has 1 failure because the original `app.py` is not available there (environment only).
- Plots and per-window prediction files exist only in the Kaggle zip. They were not inspected in this report.
