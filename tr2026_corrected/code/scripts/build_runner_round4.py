"""Generate notebooks/kaggle_gpu_runner_round4.ipynb (round-4 revision, items 7-10):
fixed runs (FD002<->FD004 source-only per-condition statistics; untuned VAE-MMD), the equal-budget random search
(scripts/hpo.py) and scripts/round4_analysis.py, reusing the finished runs of the earlier notebooks (inputs)."""
import glob, os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
ORIG = ["cross_FD001_to_FD003", "cross_FD003_to_FD001", "cross_condition_FD001_to_FD002", "cross_condition_FD003_to_FD004"]
FIXED = ["cross_condition_FD002_to_FD004_srccond", "cross_condition_FD004_to_FD002_srccond"] + [f"{s}_vaemmd" for s in ORIG]
for n in FIXED:
    assert os.path.exists(os.path.join(ROOT, "configs", f"{n}.yaml")), n
files = sorted(glob.glob(os.path.join(ROOT, "src", "pmda", "*.py"))) + sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml"))) \
    + [os.path.join(ROOT, "tests", "test_pipeline.py"), os.path.join(ROOT, "conftest.py")] \
    + [os.path.join(ROOT, "scripts", f) for f in ("run_queue.py", "status.py", "extra_analysis.py", "revision_analysis.py",
                                                   "hpo.py", "round4_analysis.py")]
NEWDIRS = FIXED + [f"{s}_tuned" for s in ORIG]
k = nbf.v4.new_notebook()
k.cells = [md("# Kaggle GPU runner: round-4 revision (items 7-10)\n\nInputs: the three datasets and the outputs of the earlier "
              "runner notebooks. Trains the fixed configurations " + ", ".join(FIXED) + ", then the equal-budget random search "
              "(20 trials per model and setting, selection on source validation RMSE, best setting re-run with 5 seeds). "
              "Output: `/kaggle/working/round4_results.zip` and the printed tables.")]
k.cells.append(code("import os\nfor d in ['src/pmda','configs','tests','scripts']: os.makedirs(f'/kaggle/working/corrected_v2/{d}', exist_ok=True)"))
for f in files:
    rel = os.path.relpath(f, ROOT)
    k.cells.append(code(f"%%writefile /kaggle/working/corrected_v2/{rel}\n" + open(f).read()))
k.cells += [
code("import glob, os, sys, subprocess, shutil\n"
     "subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'pyyaml', 'tabulate'])\n"
     "def find(pattern):\n    hits = sorted(glob.glob(pattern, recursive=True))\n    return hits[0] if hits else None\n"
     "cm_root = os.path.dirname(find('/kaggle/input/**/train_FD002.txt'))\nnv = find('/kaggle/input/**/navalplantmaintenance.csv') or '/tmp/none.csv'\n"
     "ims = find('/kaggle/input/**/ims_bearing_features.csv')\n"
     "if ims: shutil.copy(ims, '/kaggle/working/ims_bearing_features.csv')\n"
     "os.environ.update(CMAPSS_ROOT=cm_root, NAVAL_CSV=nv, IMS_FEATURES='/kaggle/working/ims_bearing_features.csv')\n"
     "prev = sorted(set(os.path.dirname(p) for p in glob.glob('/kaggle/input/**/results/within_cmapss', recursive=True)))\n"
     "print('previous results dirs:', prev)\nassert prev, 'outputs of the earlier runner notebooks are not attached'\n"
     "for p in prev:\n    shutil.copytree(p, '/kaggle/working/results', dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.h5'))\n"
     "for need in ['within_cmapss/all/dann', 'cross_condition_FD003_to_FD004/all/gru_mt', 'cross_FD001_to_FD003_coral/all/coral',\n"
     "             'cross_condition_FD002_to_FD004/all/dann', 'cross_condition_FD004_to_FD002_coral/all/coral']:\n"
     "    print(need, 'present' if os.path.exists('/kaggle/working/results/' + need) else 'MISSING')\n"
     "print({k: os.environ[k] for k in ['CMAPSS_ROOT', 'NAVAL_CSV', 'IMS_FEATURES']})\n"
     "print('finished runs reused:', len(glob.glob('/kaggle/working/results/**/metrics.json', recursive=True)))"),
code("%cd /kaggle/working/corrected_v2\n!nvidia-smi -L\n!python -m pytest -q tests 2>&1 | tail -3 | tee /kaggle/working/test_output_round4.txt"),
code("FIXED = " + repr(FIXED) + "\ncfgs = ' '.join(f'configs/{n}.yaml' for n in FIXED)\n"
     "!python scripts/hpo.py --trials 20 --workers 4 --threads 1 --gpus 2 --trial-deadline-hours 6.5 --out /kaggle/working/results --extra-configs {cfgs} > /kaggle/working/queue_round4.log 2>&1; "
     "grep -E 'pending|DEADLINE' /kaggle/working/queue_round4.log; echo END_COUNT; grep -c '^END' /kaggle/working/queue_round4.log; echo FAILS; grep -c FAIL /kaggle/working/queue_round4.log; grep FAIL /kaggle/working/queue_round4.log | head"),
code("!PYTHONPATH=src python scripts/round4_analysis.py --results /kaggle/working/results --out /kaggle/working/reports_round4 2>&1 | grep -v -i warn | grep -v 'z = ' | tail -20"),
code("import pandas as pd, glob\npd.set_option('display.width', 400)\nfor f in sorted(glob.glob('/kaggle/working/reports_round4/*.csv')):\n"
     "    if f.endswith('R4_lambda_runs.csv') or f.endswith('R4_hpo_trials.csv'):\n        d = pd.read_csv(f).drop(columns=['dir'], errors='ignore')\n"
     "    else:\n        d = pd.read_csv(f)\n    print('=====', os.path.basename(f), d.shape); print(d.round(4).to_csv(index=False))"),
code("!cd /kaggle/working && cp queue_round4.log test_output_round4.txt reports_round4/ && "
     "zip -qr round4_results.zip reports_round4 results/hpo " + " ".join(f"results/{n}" for n in NEWDIRS) + " -x '*.h5' && ls -la round4_results.zip"),
]
nbf.write(k, os.path.join(ROOT, "notebooks", "kaggle_gpu_runner_round4.ipynb"))
print("ok", len(k.cells), "cells", len(FIXED), "fixed configs")
