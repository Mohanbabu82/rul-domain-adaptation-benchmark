# Corrected pipeline (v2): leakage-free DANN evaluation for predictive maintenance

This folder is a **separate corrected version** of the capstone GRU-DANN pipeline. The original
notebook, `ALL_OUTPUTS.zip`, the dashboard and the manuscripts are not modified.

* What was wrong, what changed, why, and how each change was tested: [`CHANGES.md`](CHANGES.md)
* Which sensors are used, dropped or shared per dataset: [`docs/SENSOR_COMPATIBILITY.md`](docs/SENSOR_COMPATIBILITY.md)
* Which runs have actually executed: [`RUN_STATUS.md`](RUN_STATUS.md) (generated, never hand-edited)
* Design rationale: `capstone/methodology_redesign_2026-12-13/METHODOLOGY_REDESIGN.md`

> **Result status.** A run counts as done only when its `metrics.json` exists. Every
> experiment not listed as complete in `RUN_STATUS.md` is **PENDING**. No number in this
> folder is a claim until `python -m pmda.aggregate` has produced a summary over 5 seeds.

## Layout

```
src/pmda/        data.py (raw loaders)  prep.py (unit splits, Preprocessor, windows)
                 models.py (GRU/LSTM/GRU-MT/DANN, GRL, adapters)  train.py (masked loss, fit)
                 metrics.py  run.py (one job)  aggregate.py (seeds, CIs, tests)
                 inference.py (upload -> same preprocessing)  xai.py (integrated gradients + sanity)
configs/         8 experiment YAMLs (paths come from environment variables)
scripts/         run_queue.py (resumable job queue)  status.py (RUN_STATUS.md)  build_notebooks.py
tests/           test_pipeline.py (23 tests)  test_output.txt (last run)
notebooks/       corrected_pipeline.ipynb (walkthrough)  kaggle_gpu_runner.ipynb (full suite on Kaggle GPU)
app/app.py       Streamlit dashboard: reads metrics from result files only
results/         one folder per experiment/fold/model/seed
```

## Setup

```bash
pip install -r requirements.txt
export CMAPSS_ROOT=/path/to/CMaps            # train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt
export NAVAL_CSV=/path/to/navalplantmaintenance.csv
export IMS_FEATURES=/path/to/ims_bearing_features.csv
# build IMS features once from the raw NASA IMS text files (1st_test, 2nd_test, 3rd_test):
PYTHONPATH=src python -c "from pmda.data import extract_ims_features as f; f('/path/to/IMS_raw', '$IMS_FEATURES')"
```

Data sources (Kaggle mirrors of the original public datasets): C-MAPSS
`bishals098/nasa-turbofan-engine-degradation-simulation`, naval
`elikplim/maintenance-of-naval-propulsion-plants-data-set`, IMS `vinayak123tyagi/bearing-dataset`
(identical NASA IMS files; the old phm-datasets S3 link returns 403).

## Running

```bash
python -m pytest -q tests                                   # leakage, targets, chronology, shapes, inference
PYTHONPATH=src python -m pmda.run --config configs/within_cmapss.yaml --model dann --seed 0
PYTHONPATH=src python scripts/run_queue.py --configs configs/*.yaml --workers 2 --out results
PYTHONPATH=src python -m pmda.aggregate --results results   # -> results/summary/*_models.csv, *_tests.csv
python scripts/status.py                                    # -> RUN_STATUS.md
PYTHONPATH=src python -m pmda.xai --run results/within_cmapss/all/gru/seed0
PYTHONPATH=src streamlit run app/app.py
```

`--smoke` runs 2 epochs on a subset to check wiring. Smoke runs are flagged in `metrics.json`
and ignored by the aggregator and the dashboard.

On Kaggle: import `notebooks/kaggle_gpu_runner.ipynb`, set Accelerator to GPU and Internet on,
then Save Version → Save & Run All. It writes all sources, downloads the data, runs the tests, the
queue and the aggregation, and zips everything to `/kaggle/working/corrected_v2_results.zip`.

## Experiments (methodology levels)

| Config | Question | Split | Models |
|---|---|---|---|
| `within_cmapss` | Within-domain RUL, FD001+FD003 pooled | Engines: 20 % validation by seed, 15 fixed trajectory engines, **official test sets** | const, ridge, gru, lstm, gru_mt, dann_l0, dann |
| `cross_FD001_to_FD003`, `cross_FD003_to_FD001` | Cross-asset (cross-fault-mode, same condition) | Source train engines labelled; target train engines unlabelled; target official test | same 7 |
| `ims_lobo` | Bearing life fraction, leave-one-failed-bearing-out | 4 folds (T1_B3, T1_B4, T2_B1, T3_B3) | const, ridge, gru, lstm, gru_mt, dann_l0, dann |
| `cross_machine_adapters` | C-MAPSS → IMS life fraction via per-asset input adapters | C-MAPSS engines labelled, IMS failed bearings unlabelled + test (transductive) | const, gru_mt, dann_l0, dann |
| `cross_machine_union_median` | Same, original union + median-fill input (negative control) | as above | same 4 |
| `naval_kmc_levels`, `naval_heldout_speeds` | Compressor decay estimation (not RUL) | Held-out kMc levels / held-out speed levels | const, ridge, mlp_mt |

All: 5 seeds (0–4), Adam 1e-3, batch 128, ≤ 60 epochs, early stopping on **validation units**
(patience 10), window 30 (naval: 1), RUL cap 125, Ganin λ schedule to 1 for DANN.

Reported per experiment: seed-ensemble RMSE/MAE/R², per-seed SD, unit-cluster bootstrap 95 % CI,
PHM08 score, near-EOL (≤ 30 cycles) error, over/under-prediction share, α-λ and prognostic horizon
on trajectory engines, health macro-F1/ECE/Brier, PICP/MPIW of the seed spread, domain-probe
accuracy, Wilcoxon (Holm) DANN vs each model, TOST DANN vs gru_mt (±2 RMSE cycles).

## Guarantees enforced by tests

* Units are disjoint across train / validation / test, and no test window shares a time step with a training window.
* The preprocessor is fitted on training units only (`fitted_units` is checked).
* Masked targets (naval/IMS RUL, unlabelled target domain) contribute zero loss and are absent from metrics.
* Windows are strictly chronological per unit; duplicates are rejected.
* λ = 0 sends no adversarial gradient into the encoder; λ > 0 reverses it.
* No metric literals in `app/app.py`; inference on an upload equals the pipeline's own transform.

## Known limitations

See the end of `CHANGES.md`. In short: IMS has only 4 failed bearings (descriptive results only);
the adapters source-only reference is weak by construction; seed-spread intervals may under-cover;
the integrated-gradients sanity check on `within_cmapss/gru/seed0` gave Spearman 0.46 against a
randomised model (threshold < 0.3), so the XAI attribution **does not pass** its sanity check yet.
