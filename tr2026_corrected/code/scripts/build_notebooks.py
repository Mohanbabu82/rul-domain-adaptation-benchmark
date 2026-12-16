"""Generate notebooks/corrected_pipeline.ipynb (walkthrough) and notebooks/kaggle_gpu_runner.ipynb
(self-contained GPU runner that embeds the package source)."""
import glob, os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

# ---------------------------------------------------------------- walkthrough
nb = nbf.v4.new_notebook()
nb.cells = [
md("# Corrected pipeline walkthrough (v2)\n\nThis notebook calls the `pmda` package; it does not redefine any step. "
   "All numbers printed here are produced by this execution (provenance **C**). Raw data paths come from the "
   "environment variables `CMAPSS_ROOT`, `IMS_FEATURES`, `NAVAL_CSV` (see README)."),
code("import os, sys, json, numpy as np, pandas as pd, yaml\nsys.path.insert(0, os.path.abspath('../src'))\n"
     "from pmda import data as D\nfrom pmda.prep import Preprocessor, make_windows, assert_disjoint\nfrom pmda.run import assemble, windows_for\n"
     "print({k: os.environ.get(k) for k in ['CMAPSS_ROOT','IMS_FEATURES','NAVAL_CSV']})"),
md("## 1. Raw data with equipment identity and genuine targets"),
code("cm = pd.concat([D.load_cmapss(os.environ['CMAPSS_ROOT'], s) for s in ['FD001','FD003']])\n"
     "print(cm.groupby(['domain','partition']).unit.nunique())\nprint('RUL NaN:', cm.rul.isna().sum(), ' min RUL:', cm.rul.min())"),
code("ims = D.load_ims(os.environ['IMS_FEATURES']); ims['health'] = D.ims_health_stage(ims)\n"
     "print(ims.groupby('unit').agg(snapshots=('t','size'), failed=('failed','first'), first=('timestamp','min'), last=('timestamp','max')))"),
code("nav = D.load_naval(os.environ['NAVAL_CSV'])\nprint('rows', len(nav), 'kMc levels', nav.kMc.nunique(), 'kMt levels', nav.kMt.nunique(), 'speeds', nav.ship_speed.nunique())\n"
     "print('naval RUL defined for', nav.rul.notna().sum(), 'rows; kMc/kMt in inputs:', any(c in D.NAVAL_FEATURES for c in ['kMc','kMt']))"),
md("## 2. Unit-level split, train-only preprocessing, windows (within-domain config, seed 0)"),
code("cfg = yaml.safe_load(open('../configs/within_cmapss.yaml'))\ndf, feats, split, _ = assemble(cfg, 0)\nassert_disjoint(split)\n"
     "print({k: len(v) for k, v in split.items()})\npre = Preprocessor(feats).fit(df[df.unit.isin(split['train'])])\n"
     "print('fitted on', len(pre.fitted_units), 'training engines; kept', len(pre.kept), 'features; dropped', [f for f in feats if f not in pre.kept])"),
code("dom = {d: i for i, d in enumerate(sorted(df.domain.unique()))}\nW = windows_for(df, pre.kept, split, cfg, pre, dom)\n"
     "for k, (X, M) in W.items(): print(k, X.shape, 'units', M.unit.nunique(), 'labelled', int(M.mask_y.sum()))\n"
     "tr = {(u, t) for u, a, b in zip(W['train'][1].unit, W['train'][1].t_start, W['train'][1].t_end) for t in np.arange(a, b + 1)}\n"
     "te = {(u, t) for u, a, b in zip(W['test_all'][1].unit, W['test_all'][1].t_start, W['test_all'][1].t_end) for t in np.arange(a, b + 1)}\n"
     "print('time steps shared by train and test windows:', len(tr & te))"),
md("## 3. Automated tests"),
code("import subprocess\nr = subprocess.run([sys.executable, '-m', 'pytest', '-q', '../tests'], capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': '../src'})\nprint(r.stdout[-1500:])"),
md("## 4. Results available in `../results` (aggregated over the seeds completed by every model)\n\n"
   "Experiments with missing runs are summarised only over the seeds that every model has completed; see README for the run status."),
code("from pmda.aggregate import main as agg\nagg(['--results', '../results'])"),
]
nbf.write(nb, os.path.join(ROOT, "notebooks", "corrected_pipeline.ipynb"))

# ---------------------------------------------------------------- Kaggle runner
files = sorted(glob.glob(os.path.join(ROOT, "src", "pmda", "*.py"))) + sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml"))) \
    + [os.path.join(ROOT, "tests", "test_pipeline.py"), os.path.join(ROOT, "conftest.py")] \
    + [os.path.join(ROOT, "scripts", f) for f in ("run_queue.py", "status.py", "exp1_dataset_validation.py", "analyze.py")]
k = nbf.v4.new_notebook()
k.cells = [md("# Kaggle GPU runner: complete experimental protocol (corrected pipeline v2)\n\n"
              "Settings: Accelerator **GPU T4 x2**, Internet ON, and these three datasets attached as inputs "
              "(committed runs cannot download new datasets): `bishals098/nasa-turbofan-engine-degradation-simulation`, "
              "`elikplim/maintenance-of-naval-propulsion-plants-data-set`, `vinayak123tyagi/bearing-dataset`.\n\n"
              "Steps: tests -> Experiment 1 (dataset validation) -> all configs x models x seeds (seed-major, GPU) -> "
              "aggregation -> analysis (ablations, plots, conformal intervals, XAI, domain plots, manifest) -> zip. "
              "New jobs stop being launched after 9.5 h so that the analysis finishes inside Kaggle's 12 h limit; "
              "anything not launched is listed as PENDING in RUN_STATUS.md. Output: `/kaggle/working/corrected_v2_results.zip`.")]
for f in files:
    rel = os.path.relpath(f, ROOT)
    k.cells.append(code(f"%%writefile /kaggle/working/corrected_v2/{rel}\n" + open(f).read()))
k.cells[1:1] = [code("import os\nfor d in ['src/pmda','configs','tests','scripts']: os.makedirs(f'/kaggle/working/corrected_v2/{d}', exist_ok=True)")]
k.cells += [
code("import glob, os, sys, subprocess\n"
     "subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'pyyaml', 'tabulate'])\n"
     "def find(pattern):\n    hits = sorted(glob.glob(pattern, recursive=True))\n    return hits[0] if hits else None\n"
     "cm = find('/kaggle/input/**/train_FD001.txt'); nv = find('/kaggle/input/**/navalplantmaintenance.csv')\n"
     "ims_dir = find('/kaggle/input/**/1st_test')\n"
     "if not (cm and nv and ims_dir):  # interactive fallback only\n"
     "    import kagglehub\n"
     "    cm = cm or os.path.join(kagglehub.dataset_download('bishals098/nasa-turbofan-engine-degradation-simulation'), 'train_FD001.txt')\n"
     "    nv = nv or os.path.join(kagglehub.dataset_download('elikplim/maintenance-of-naval-propulsion-plants-data-set'), 'navalplantmaintenance.csv')\n"
     "    ims_dir = ims_dir or os.path.join(kagglehub.dataset_download('vinayak123tyagi/bearing-dataset'), '1st_test')\n"
     "cm_root = os.path.dirname(cm)\n"
     "if not os.path.exists(os.path.join(cm_root, 'train_FD002.txt')): cm_root = os.path.dirname(find('/kaggle/input/**/train_FD002.txt'))\n"
     "os.environ.update(CMAPSS_ROOT=cm_root, NAVAL_CSV=nv, IMS_FEATURES='/kaggle/working/ims_bearing_features.csv')\n"
     "ims_root = os.path.dirname(ims_dir)\n"
     "# 3rd_test may be nested as 3rd_test/4th_test/txt; extract_ims_features searches recursively inside each folder\n"
     "print({k: os.environ[k] for k in ['CMAPSS_ROOT', 'NAVAL_CSV', 'IMS_FEATURES']}, ims_root, os.listdir(ims_root))\n"
     "sys.path.insert(0, '/kaggle/working/corrected_v2/src')\nfrom pmda.data import extract_ims_features\n"
     "if not os.path.exists(os.environ['IMS_FEATURES']):\n    df = extract_ims_features(ims_root, os.environ['IMS_FEATURES']); print(df.groupby('unit').size())"),
code("%cd /kaggle/working/corrected_v2\n!nvidia-smi -L\n!python -m pytest -q tests 2>&1 | tail -3 | tee /kaggle/working/test_output.txt"),
code("!PYTHONPATH=src python scripts/exp1_dataset_validation.py --out /kaggle/working/reports/exp1_dataset_validation 2>&1 | tail -25"),
code("!python scripts/run_queue.py --configs configs/*.yaml --workers 4 --threads 1 --gpus 2 --deadline-hours 9.5 --out /kaggle/working/results > /kaggle/working/queue.log 2>&1; tail -5 /kaggle/working/queue.log; grep -c '^END' /kaggle/working/queue.log; grep FAIL /kaggle/working/queue.log | head"),
code("!PYTHONPATH=src python -m pmda.aggregate --results /kaggle/working/results > /kaggle/working/summary.txt 2>&1; tail -60 /kaggle/working/summary.txt"),
code("!PYTHONPATH=src python scripts/analyze.py --results /kaggle/working/results --out /kaggle/working/reports 2>&1 | grep -v -i warn | tail -30"),
code("!python scripts/status.py --results /kaggle/working/results --out /kaggle/working/reports/RUN_STATUS.md 2>&1 | tail -3"),
code("import pandas as pd, glob\npd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)\n"
     "R = '/kaggle/working/reports'\n"
     "def show(path, cols=None, q=None):\n    for f in sorted(glob.glob(path)):\n        d = pd.read_csv(f)\n        if q: d = d.query(q)\n"
     "        if cols: d = d[[c for c in cols if c in d.columns]]\n        print('=====', f); print(d.round(4).to_csv(index=False))\n"
     "show(f'{R}/tables/all_ensemble_results.csv', ['experiment','model','n_seeds','n_units','n_obs','RMSE','RMSE_ci95_lo','RMSE_ci95_hi','RMSE_seed_mean','RMSE_seed_sd','MAE','R2','phm08','eol30_RMSE','eol30_bias','over_pred_share','late_gt_tol_share','alpha_lambda_0.5','prognostic_horizon_mean','health_macro_f1','health_ece','health_brier','domain_probe_acc','picp','mpiw'])\n"
     "show(f'{R}/tables/*_tests.csv')\nshow(f'{R}/tables/ims_lobo_per_bearing.csv'); show(f'{R}/tables/ims_lobo_pooled.csv')\n"
     "show(f'{R}/ablations/ablation_table.csv')\nshow(f'{R}/uncertainty/conformal_summary.csv', q='nominal == 0.9')\n"
     "show(f'{R}/uncertainty/seed_ensemble_intervals.csv', q='nominal == 0.9')\nshow(f'{R}/tables/domain_probe.csv')\n"
     "show(f'{R}/xai/stability.csv'); show(f'{R}/xai/sanity_per_seed.csv')\nprint(open(f'{R}/RUN_STATUS.md').read()[:3000])"),
code("!cd /kaggle/working && cp queue.log test_output.txt summary.txt reports/ && zip -qr corrected_v2_results.zip results reports ims_bearing_features.csv && ls -la corrected_v2_results.zip"),
]
nbf.write(k, os.path.join(ROOT, "notebooks", "kaggle_gpu_runner.ipynb"))
print("ok")
