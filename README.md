# Leakage-Free Benchmark of Unsupervised Domain Adaptation for RUL Prediction

> **IEEE Transactions on Reliability submission (2026):** the code and result tables for the article *"Does Adversarial Domain Adaptation Improve Remaining-Useful-Life Prediction Under Unit-Level Evaluation?"* are in [`tr2026_corrected/`](tr2026_corrected/README.md). Everything below this note describes an **earlier, separate benchmark study** (`ieee_fixed/`, `ieee_paper/`). It uses a different protocol, and the article does not use its numbers.

Code, results and paper draft for a benchmark of unsupervised domain adaptation (UDA) for **remaining useful life (RUL)** prediction across operating conditions, on **NASA C-MAPSS** (FD001–FD004) and **NASA IMS bearings**. The paper is being prepared for *IEEE Transactions on Reliability*.

Methods compared on one shared backbone: **Source-only, DANN, MMD, Deep CORAL, ADDA**, and a hybrid (**HCDA**: adversarial + MMD + health-stage head). The study also compares **label-free model selection** criteria (source validation, DEV, degradation- and rate-consistency).

## Key results

C-MAPSS cross-condition transfer, average over 12 source→target pairs (official test sets, RUL capped at 125, 3 seeds):

| Method      | RMSE | MAE | PHM score (median) |
|:------------|-----:|----:|------:|
| Source-only | 22.65 | 17.05 | 3669 |
| ADDA        | 28.82 | 21.77 | 10184 |
| Deep CORAL  | 20.88 | 15.53 | 2096 |
| MMD         | **19.92** | **14.50** | 1720 |
| DANN        | 20.50 | 15.47 | **1466** |

- Unsupervised adaptation helps: MMD, DANN and CORAL cut target RMSE from 22.6 to about 20.
- The health-stage multi-task head and per-condition normalisation matter more than the choice of DA loss (see the ablation table).
- On IMS bearings (transductive, 5 seeds), DANN gives the lowest average RMSE (19.6 vs 27.9 source-only).
- For label-free model selection, plain source validation is the best single criterion. A top-5 source-validation ensemble helps a little.

Full tables: [`ieee_fixed/RESULTS_SUMMARY.md`](ieee_fixed/RESULTS_SUMMARY.md) and [`ieee_fixed/tables/`](ieee_fixed/tables/).

## Leakage-free protocol

- Source data is split **by engine** (80/20). Overlapping windows are never split at random.
- Targets are scored on the **official C-MAPSS test sets** (last window per engine, labels from `RUL_FDxxx.txt`).
- Target training data is **unlabelled**. Models are selected on source validation engines only.
- Domains share the same 14 sensors (C-MAPSS) or the same 9 vibration features (IMS).
- Inputs are z-scored per operating condition (KMeans on the 3 settings, fitted on each domain's own unlabelled training data).

## Repository layout

```
ieee_fixed/
  capstone_fixed_DA_RUL.ipynb   Kaggle notebook that runs the full benchmark end to end
  RESULTS_SUMMARY.md            All result tables with notes
  code/
    dapm.py         Core: data pipeline, CNN-GRU backbone, DANN/MMD/CORAL/ADDA, metrics
    hybrid.py       HCDA hybrid method
    selection.py    Label-free model selection study (logs every checkpoint)
    ims.py          IMS bearing cross-test experiment
    ablate.py       DANN ablations
    runqueue.py, runhyb.py, ims_hyb.py   Batch runners
    aggregate.py, report.py, stats.py, analyze_sel.py   Tables and significance tests
    figs.py, paperfigs.py                Figures
  results/          Raw per-run results (JSON lines)
  tables/           CSV tables used in the paper
  figures/          t-SNE and RUL prediction plots
ieee_paper/
  main.tex, refs.bib, figs/   IEEEtran LaTeX source
  main.pdf                    Compiled draft
legacy/
  finalcode_gpu.ipynb   Original capstone notebook (multi-dataset DANN). Kept for reference;
                        it has the data-leakage problems the benchmark fixes.
```

`ieee_fixed/results/results_selection.jsonl.gz` is gzip-compressed (about 50 MB uncompressed). Unpack it with `gunzip -k` before running `analyze_sel.py`.

## Datasets

Raw data is not in this repository. Download it from the original sources:

- **NASA C-MAPSS turbofan engine degradation**: [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). You need `train_FD00x.txt`, `test_FD00x.txt` and `RUL_FD00x.txt` for x = 1..4. The notebook downloads them automatically if they are missing.
- **NASA IMS bearings** (University of Cincinnati, Center for Intelligent Maintenance Systems): same NASA repository. The IMS experiment expects a feature CSV (`NASA_IMS_Vibration_Features.csv`) with 9 time and frequency features per channel, produced by the feature-extraction cell of `legacy/finalcode_gpu.ipynb`.

## How to reproduce

**Easiest: Kaggle.** Upload `ieee_fixed/capstone_fixed_DA_RUL.ipynb` to Kaggle and run all cells. PyTorch is preinstalled. A CPU works, and a GPU is faster.

**Locally:**

```bash
pip install -r requirements.txt
mkdir -p /tmp/work /tmp/data/cmapss
cp ieee_fixed/code/*.py /tmp/work/
# put train_/test_/RUL_FD00x.txt in /tmp/data/cmapss

# one transfer
python /tmp/work/dapm.py --root /tmp/data/cmapss --src FD001 --tgt FD002 --method dann --seed 0 --out /tmp/work/results_main.jsonl

# full C-MAPSS grid (all pairs x methods x seeds), then tables
python /tmp/work/runqueue.py
python /tmp/work/report.py
```

The batch scripts currently use the fixed working paths `/tmp/work` (code and results) and `/tmp/data/cmapss` (data), as in the commands above.

## Citation

The paper is in preparation. Until it is published, please cite this repository.

## License

[MIT](LICENSE)
