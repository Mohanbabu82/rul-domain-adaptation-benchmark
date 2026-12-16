# Post-hoc tables (provenance P)

Source: Kaggle notebook notebook264fe08b12, Version 2 (CPU, 57 s, 2026-12-15).
It trains nothing. It reads the archived run folders of notebook5fdc16056a (v2, 405 runs) and
notebook797ed20f3e (v3, 135 runs) that are attached as inputs, and prints CSV blocks, each followed by its MD5.
Script: /home/user/posthoc_kaggle/posthoc_dump.py (copy in this folder: posthoc_dump.py).

| file | how transcribed | check |
|---|---|---|
| P_check_ensemble_rmse.csv | verbatim from the log | MD5 e8c90fa3... matches; every value equals the published seed-ensemble RMSE (Table III) |
| P_per_seed_rmse_summary.csv | verbatim | MD5 9470c853... matches |
| P_conformal_split_090.csv | verbatim (v2 reports/uncertainty/conformal_summary.csv, split conformal, nominal 0.9) | MD5 105207ee... matches |
| P_signed_error_summary.csv | computed in the browser from the printed per-engine blocks P_signed_error_<setting>.csv (signed error of the seed ensemble, rounded to 0.01 cycle): mean, SD (n-1), quantiles (linear interpolation, numpy default), min, max, MAE, share > 0 | RMSE recomputed from the rounded errors equals the ensemble RMSE to <= 0.0009 cycles for all 40 model-setting pairs; within-domain MAE and over-prediction shares equal RESULTS_REPORT.md s2 and s5 |

The per-engine blocks themselves (MD5 in the log) were not transcribed to save transfer; they can be
re-created by running posthoc_dump.py on the two Kaggle outputs.
