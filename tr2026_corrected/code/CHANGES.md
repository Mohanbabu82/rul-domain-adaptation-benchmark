# Change log: corrected version v2 versus the original implementation

Original implementation (left untouched): `capstone/finalcode_gpu.ipynb` and the executed notebook upload, `ALL_OUTPUTS.zip` (`FINAL_PREDICTION_SYSTEM/app.py`, models, arrays). Audit references: `capstone/forensic_audit_2026-12-13/`. Methodology: `capstone/methodology_redesign_2026-12-13/METHODOLOGY_REDESIGN.md`.

"Tested by" names the automated test in `tests/test_pipeline.py` (T-…) or the executed check. Every test listed passed on 2026-12-13 (23 passed, `tests/test_output.txt`).

| # | Req. | What was wrong (original, with source) | What was changed (v2) | Why it is necessary | How it was tested |
|---|---|---|---|---|---|
| 1 | 1 | Preprocessing ran on merged intermediate tables. IMS features came from filesystem-ordered files (cells 4–10) | `pmda.data` reads the **raw** files: C-MAPSS `train/test/RUL_FD00x.txt` (Kaggle `bishals098/…`, v1), naval `navalplantmaintenance.csv` (Kaggle `elikplim/…`, v1) and the 9,464 raw IMS snapshot files (Kaggle `vinayak123tyagi/bearing-dataset`, v1). `extract_ims_features` recomputes the original 9 statistics per bearing channel | Reproducibility from the source data | Rebuilt IMS features equal the archived ones exactly (T2-B1 RMS max abs diff 1.1e-16 over 984 snapshots). T-cmapss_rul_is_genuine |
| 2 | 2, 3 | Random 80/20 split of stride-1 windows: 95.2 % of test windows overlapped a training window by 29/30 steps (cell 17; audit L1) | `prep.split_units` assigns whole **units** (engine, bearing, naval decay level) to train / val / test **before** windowing. `make_windows` builds windows inside one unit only. Official C-MAPSS test engines plus a fixed 15-engine trajectory hold-out never change with the seed | Removes window and engine leakage | T-unit_split_disjoint_and_complete, T-windows_never_cross_units_or_sets (no shared (unit, step) between train and test), T-cmapss_config_split_has_no_shared_engines |
| 3 | 4 | Clipping, median imputation, StandardScaler and PCA were fitted on all 66,749 rows (cells 10, 16) | `prep.Preprocessor` fits variance filter, 0.5/99.5 % clipping, median and z-score on **training units only**, per asset. It is saved as `preprocessor.json` with the list of fitted units. PCA removed (the original never used it) | Prevents test statistics leaking into training | T-preprocessor_uses_training_rows_only, T-preprocessor_roundtrip |
| 4 | 5, 7 | Naval and IMS RUL were NaN, then `fillna(0)`: 21,340 windows had target 0 (cell 16; audit L4) | Missing targets stay NaN with `mask_y = 0`. They never enter a loss or a metric. Naval has no RUL at all. IMS uses a **life fraction** only for the 4 bearings that failed. C-MAPSS RUL = genuine (train: last cycle − cycle; test: from `RUL_FD00x`) | Placeholder targets made pooled R² meaningless | T-masked_targets_are_nan_not_zero, T-naval_has_no_rul_and_targets_not_inputs, T-ims_rul_only_for_failed_bearings_and_never_zero_filled, T-cmapss_rul_is_genuine |
| 5 | 6 | One label set was forced onto all datasets | Per-sample masks (`mask_y`, `mask_health`) and a masked loss (sum over labelled samples / their count). Target-domain samples in DA runs get both masks set to 0 | Allows multitask training without inventing labels | T-masked_loss_ignores_unlabelled_samples |
| 6 | 8 | IMS windows followed `os.walk` order (49.8 % chronological). The three campaigns were concatenated and channels pooled. Naval rows were treated as a time series | IMS: one unit per **bearing**, sorted by file timestamp, never crossing tests. C-MAPSS: unit = subset × partition × engine. Naval: unit = kMc level; window length 1 (steady state, no sequence) | Correct equipment identity and time order | T-ims_chronological_within_each_bearing, T-make_windows_orders_by_time_and_rejects_duplicates, T-cmapss_cycles_increase_by_one |
| 7 | 9 | Union of 115 columns with median fill: every foreign column became a constant, so the domain was readable from the input (audit P11) | Default: each experiment stays within one sensor space. Cross-machine: **per-asset input adapters** (Dense 32 + LayerNorm per asset). The original union + median encoding is kept only as the negative control `cross_machine_union_median`. Mapping documented in `docs/SENSOR_COMPATIBILITY.md` | Zero or median fill creates no semantic equivalence between sensors | Adapter path smoke-tested; preprocessing keep-rule tested (T-preprocessor_feature_count_matches_model_input) |
| 8 | 10 | GRL math was correct (audit P13), but λ was constant. The loss mixed Huber×0.5 (unscaled cycles) with CE. Selection monitored the **test** set (cell 17, lines 377–439) | GRL is a layer with a variable λ (Ganin schedule, `lambda_max` in config). Masked loss L = w_h·CE + w_r·MSE(y/scale) + w_d·CE_domain. Domain-balanced batches. Checkpoint selected by **validation-unit** RMSE; test units are evaluated once after training | Correct adversarial training and no test-set selection | T-grl_reverses_and_scales_gradient (−λ·grad, identity forward, zero at λ = 0), T-masked_loss_ignores_unlabelled_samples |
| 9 | 11, 13 | Baselines used different splits, stratification, losses, rescaling and epochs. Held-out sets overlapped only 1,096 / 12,179 windows (audit M5) | All models in one experiment share the same split file, preprocessor, windows, loss scale, batch size, epoch cap (60), patience (10) and selection rule. `pmda.aggregate` **refuses** a comparison if test (unit, t_end) keys differ, and uses only seeds completed by every model. Adds `const` and `ridge` references | Fair comparisons on identical observations | Aggregation key check runs on every summary |
| 10 | 12 | No ablation of the adversarial part | `dann_l0`: identical DANN with λ fixed at 0 (domain head trained, encoder receives no adversarial gradient). `gru_mt`: no domain head | Isolates the effect of gradient reversal | T-dann_l0_gives_encoder_no_domain_gradient |
| 11 | 14 | Histories partly lost; `lstm_results.csv` overwritten; no split ids; no seeds | Each run saves `config_resolved.json`, `split_units.csv`, `preprocessor.json`, `model_spec.json`, `model.weights.h5`, `history.csv`, `predictions_test.csv` / `_test_all` / `_traj`, `metrics.json`, `probe.json`, `env.json`, `run.log`. Seeds are set for Python, NumPy and TF | Traceability of every number | Files present in every executed run directory |
| 12 | 15 | Parameters were hard-coded in cells | YAML configs in `configs/` (8 experiments). `scripts/run_queue.py` runs them resumably | Reproducible configurations | All 8 configs executed at least in smoke mode |
| 13 | 16 | Dashboard showed typed 91.22 % / 87.52 % / 99.91 % (app.py lines 885–897) | `app/app.py` reads `metrics.json` and `summary/*.csv` only. Smoke runs are flagged. Demo inputs come from official **test** engines | No unverifiable numbers | T-dashboard_has_no_hardcoded_metrics |
| 14 | 17 | The app never scaled uploads (scaler not saved). 27 / 30 demo windows were training windows | `pmda.inference.prepare_upload` applies the run's saved `Preprocessor` and the same window builder | Inference = training transformation | T-dashboard_inference_uses_training_preprocessor (identical arrays) |
| 15 | — | Naval health label was a threshold of input features kMc/kMt. 234 rows on the δ = 0.04 boundary | kMc, kMt and their transforms are removed from naval inputs. The target is compressor decay % (condition estimation). The boundary is rounded to 6 decimals before thresholding | Removes target leakage | T-naval_has_no_rul_and_targets_not_inputs |
| 16 | — | XAI on the first 5,000 windows (all FD001), constant features scored, no sanity check | `pmda.xai`: integrated gradients on domain-stratified test windows, kept features only, randomised-model sanity check | Valid explanation protocol | Executed on `within_cmapss/gru/seed0` (output in that folder) |
| 17 | — | Plain-text ngrok token in the notebook | No tunnelling code; the dashboard runs locally | Security | Searched v2 sources: no token or auth string |

## Not changed (kept on purpose)

- GRU-DANN layer sizes (GRU128 → GRU64 → Dense128 → heads 64), dropout rates, Adam with lr 1e-3, batch 128, 30-step windows, and the C-MAPSS health thresholds (> 100 / 30–100 / ≤ 30). The LSTM and GRU baseline architectures are kept too.
- The decision rule in the dashboard (CRITICAL ≤ 20 cycles, WARNING ≤ 60). It is labelled as a policy, not a result.

## Known limitations of v2

- **IMS:** the failure time is assumed to be the last snapshot, and life fraction assumes linear decline. With n = 4 failed bearings the IMS results are descriptive only.
- **Cross-machine with adapters:** a source-only model cannot train the IMS adapter. Only DANN trains it, through the adversarial gradient. The honest source-only reference is therefore the `union_median` control together with `const`.
- **Seed-ensemble intervals** capture epistemic spread only and may under-cover. Coverage is reported, not assumed.
- **Not implemented:** C-MAPSS ↔ naval semantic-subset experiment (S2), FD002/FD004 cross-condition, and MC-dropout intervals.

## Extended protocol (2026-12-14, approved by the user)

Added after the associate-editor review. The 405 original runs and their Holm families are unchanged; every new experiment writes to its own folder.

| Item | What was added | Where |
|---|---|---|
| A. Leakage control | New data level `leakage`: the FD001+FD003 training-partition engines, split either by **unit** (20 % test engines fixed by `FIXED_HOLDOUT_SEED`, val 20 % of the rest by seed) or by **window** (20 % of all windows fixed, val 20 % of the rest by seed). In window mode the preprocessor is necessarily fitted on all engines; this is part of the leaky condition being measured. 7 models × 5 seeds × 2 modes | `src/pmda/run.py` (`assemble`, `windows_for`), `configs/leakage_{unit,window}_split.yaml` |
| C. Constant-λ sweep | DANN with constant λ ∈ {0.1, 0.3, 1, 3}, 5 seeds, for `within_cmapss` and `cross_FD001_to_FD003` | `configs/*_lamconst*.yaml` |
| C. Probe redesign | Balanced sample (≤ 1,500 windows per domain), GroupKFold by unit, balanced accuracy, logistic and MLP(64) probes, raw-input reference | `scripts/extra_analysis.py` (part C) |
| D. Deep CORAL | Second DA method (Sun & Saenko 2016) on the shared feature layer: mean over domain pairs of ‖C_i − C_j‖²_F / (4d²). Weight fixed a priori at 100 (same order as the scaled RUL loss at initialisation; not tuned on any result). Same GRU-MT architecture, domain-balanced batches | `src/pmda/train.py` (`coral_loss`), `src/pmda/models.py`, `configs/*_coral.yaml` (5 settings) |
| B. Near-EOL statistics | True RUL ≤ 30, last test window per engine: unit-bootstrap CIs, paired ΔRMSE with CIs, Wilcoxon on |error| and signed error, Holm per setting | `scripts/extra_analysis.py` (part B) |
| E. Error by RUL bin | Signed error by true-RUL bin 0–30 / 31–60 / 61–90 / 91–125 | `scripts/extra_analysis.py` (part E) |
| Runner | Kaggle runner for the 15 new configs (135 runs) + analysis; reuses the v2 results as an input | `scripts/build_runner_extended.py` → `notebooks/kaggle_gpu_runner_extended.ipynb` |

Tests: 27 pass (added `test_leakage_split_modes_are_well_formed`, `test_coral_loss_zero_for_identical_and_positive_for_shifted`).
Status: implemented and smoke-tested on CPU; **GPU run DONE 2026-12-15 (see below)** (no extended result may be cited until the Kaggle run finishes).

### Extended run status (2026-12-15)
- Executed as Kaggle notebook797ed20f3e Version 3 (GPU T4 x2; runner launched with `--gpus 1`, i.e. all 4 workers on GPU 0, after earlier T4 x2 versions 1 and 2 stayed queued and were cancelled). 135/135 runs finished, 0 failures, 7536 s.
- pytest on Kaggle: 26 passed, 1 failed (`test_dashboard_has_no_hardcoded_metrics`: `app/app.py` is not copied by the runner); no pipeline test failed.
- Printed tables copied to `tr_manuscript_2026-12-14/figures/data/ext/` (checksum-verified against the log page).

## Revision runs for the peer review (2026-12-16)
Requested by the user after the simulated TR review (`capstone/tr_peer_review_2026-12-15/`). Existing behaviour is unchanged;
all additions are opt-in. Backup of the code before these edits: `capstone/corrected_v2_backup_before_revision_2026-12-16.zip`.
- **R2-01 source-only preprocessing.** New config key `norm_stats: source`: one Preprocessor (variance filter, clipping,
  imputation, z-score) fitted on the labelled source training units only and applied to every domain. Configs
  `*_srcnorm.yaml` for the four original transfers (models const, ridge, gru, gru_mt, dann_l0, dann).
- **R2-02 ablation controls.** New model kinds `gru_mt_noh` (GRU-MT network, health-loss weight 0) and `gru_mt_bal`
  (GRU-MT trained with the DANN sampler: domain-balanced batches including unlabelled target windows, no domain head,
  no alignment loss). Configs `*_ablctrl.yaml` for the five C-MAPSS settings.
- **R2-08 extra transfers.** `cross_condition_FD002_to_FD001`, `FD004_to_FD003`, `FD002_to_FD004`, `FD004_to_FD002`
  (+ `_coral`), same protocol as the existing condition transfers (per-condition statistics).
- `scripts/revision_analysis.py`: paired contrasts with engine bootstrap CIs, two-level seed x engine bootstrap CIs,
  bootstrap p for delta RMSE (primary), Wilcoxon (secondary), Holm per setting, three-way TOST classes (margin 2).
- `scripts/build_runner_revision.py` -> `notebooks/kaggle_gpu_runner_revision.ipynb` (17 configs, 330 jobs).
- Checked locally on synthetic C-MAPSS-format data only (no real-data numbers): pytest 24 passed / 3 skipped (data),
  every new config type ran, and the analysis produced all six tables from a 2-seed, 2-epoch mini queue.

## Round-4 revision (2026-12-16, review items 7-10)
Requested by the user ("fix this issues", 15-item review). Existing behaviour is unchanged; all additions are opt-in.
Backup before these edits: `capstone/backup_corrected_v2/corrected_v2_src_before_round4_2026-12-16.tar.gz`.
- **Item 8, equal tuning budget.** `scripts/hpo.py`: for each of the four original C-MAPSS transfers and each of gru,
  gru_mt, dann, coral, vae_mmd, 20 random trials (seed 0). Shared ranges for every model: lr log-uniform [3e-4, 3e-3],
  batch size {64, 128, 256}, patience {10, 20}; health-loss weight log-uniform [0.1, 3] for multitask models;
  method-specific: DANN lambda_max [0.03, 3], CORAL weight [1, 1000], VAE-MMD MMD weight [0.1, 100] and KL weight
  [1e-4, 1e-1] (all log-uniform). Selection without target labels: lowest RMSE on the labelled source validation units.
  The chosen setting is re-run with seeds 0-4 (`<setting>_tuned`). Trials are launched trial-index-major and the
  selection uses only trial indices finished for every model, so a deadline cannot give one model more trials.
  Run option `--hp JSON` (run.py) merges a hyper-parameter set into the config.
- **Item 9, a recent IEEE TR method.** Model kind `vae_mmd`: re-implementation from the published abstract of
  Shu et al. (IEEE Trans. Rel., 2025, RKHS-based cross-domain RUL): variational encoder on the same GRU backbone,
  RUL/health heads on the latent code, input reconstruction, and multi-kernel Gaussian MMD (RKHS mean-embedding
  distance, median-heuristic bandwidths x{0.25,0.5,1,2,4}) between source and target latent means. The paper's full
  text was not accessible, so this is NOT the authors' model. Untuned defaults fixed a priori (mmd 1, kl 1e-3,
  recon 1): configs `*_vaemmd.yaml`; tuned version through item 8.
- **Item 10, clean FD002<->FD004 normalisation arm.** `norm_stats: source` together with `norm_by_condition: true`
  now means per-operating-condition statistics fitted on the labelled SOURCE training units only (raised a ValueError
  before). Allowed only when every target condition occurs in the source. Configs
  `cross_condition_FD002_to_FD004_srccond.yaml`, `cross_condition_FD004_to_FD002_srccond.yaml`.
- **Item 7, realized lambda.** `scripts/round4_analysis.py` part lambda: from every GRU-DANN `history.csv`
  (Ganin schedule), epochs run, best-validation epoch, lambda at that epoch and at the last epoch.
- Runner `scripts/build_runner_round4.py` -> `notebooks/kaggle_gpu_runner_round4.ipynb`.
- Tests: 28 passed, 1 skipped locally with real C-MAPSS (added `test_mk_mmd_zero_for_identical_and_positive_for_shifted`,
  `test_vae_mmd_outputs_and_loss_terms`); hpo.py and round4_analysis.py checked end to end on a 2-epoch smoke queue.
