# Code and result tables for the IEEE Transactions on Reliability submission (2026)

**Article:** "Does Adversarial Domain Adaptation Improve Remaining-Useful-Life Prediction Under Unit-Level Evaluation? A Leakage-Controlled Study on Turbofan, Bearing, and Naval Propulsion Data" (under review).

This folder holds the corrected pipeline (`code/`, Python package `pmda`) and the tables behind every number in the article. The rest of the repository holds an earlier, separate benchmark study (`ieee_fixed/`, `ieee_paper/`) and the original capstone notebook (`legacy/`). They are not used by this article.

## Contents
| Path | What it is |
|---|---|
| `code/src/pmda/` | Data loaders, unit-level splits and preprocessing (`prep.py`, `run.py`), models (`models.py`), training (`train.py`), metrics and statistics (`metrics.py`, `aggregate.py`), post-hoc analyses, XAI |
| `code/configs/` | One YAML per experiment, covering the main protocol, the extended runs, and revision runs R1 (`*_srcnorm`), R2 (`*_ablctrl`) and R3 (new cross-condition pairs) |
| `code/scripts/` | `run_queue.py` (resumable job queue), `analyze.py`, `extra_analysis.py`, `revision_analysis.py` (all paired contrasts, bootstrap CIs, TOST, Holm), runner-notebook builders |
| `code/notebooks/` | The Kaggle GPU runner notebooks that produced the results: main, extended, revision |
| `code/tests/` | pytest suite. `test_dashboard_has_no_hardcoded_metrics` needs `app/app.py` and fails when only the package is copied |
| `result_tables/main_v2/` | Main protocol: 405 runs, 5 seeds |
| `result_tables/extended/` | Extended runs A–D: 135 runs. Includes the SHA-256 of the log tables |
| `result_tables/posthoc/` | Summaries of the archived predictions (no retraining) |
| `result_tables/revision/` | Revision runs R1–R3: 330 runs |
| `result_tables/round4/` | Round-4 runs (Kaggle notebook af3da487dc v1, 600 jobs, 0 failures): equal-budget tuning (`R4_hpo_*`, `R4_tuned_*`), VAE-MMD with defaults (`R4_vae_default_contrasts.csv`), source-only per-condition statistics for FD002↔FD004 (`R4_srccond_*`), realized gradient-reversal weight at the restored epoch (`R4_lambda_at_stop.csv`); each checked by SHA-256 against the run log |
| `scripts_paper/make_r4_tables.py` | Turns the round-4 CSVs into Table VII, the last rows of Table V, and Tables S9–S12 |
| `scripts_paper/build_docx.py` | Builds the Word copy of the article from the LaTeX source and its compiled .aux/.bbl |
| `scripts_paper/make_rev_tables.py` | Turns the revision CSVs into the LaTeX tables of the article (Tables V–VII, S4–S6) |

## Reproduce
```bash
cd code
pip install -r requirements.txt
export CMAPSS_ROOT=/path/to/CMaps            # NASA C-MAPSS train/test/RUL files
export NAVAL_CSV=/path/to/navalplantmaintenance.csv
export IMS_FEATURES=/path/to/ims_bearing_features.csv
PYTHONPATH=src python -c "from pmda.data import extract_ims_features as f; f('/path/to/IMS_raw', '$IMS_FEATURES')"
PYTHONPATH=src python scripts/run_queue.py --configs configs/within_cmapss.yaml   # one experiment
PYTHONPATH=src python scripts/revision_analysis.py --results RESULTS --out OUT   # revision tables
```
The full suite was run on Kaggle (GPU T4 ×2) with the notebooks in `code/notebooks/`. With five seeds per model, the main protocol is 405 runs, the extended runs 135 and the revision runs 330. Data are public: NASA C-MAPSS, the NASA/UC IMS bearing data, and the UCI condition-based maintenance of naval propulsion plants data.

Integrity: `SHA256SUMS.txt` lists every file in this folder.

License: MIT (see the repository root).
