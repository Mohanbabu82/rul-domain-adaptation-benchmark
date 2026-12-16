"""Generate notebooks/kaggle_gpu_runner_extended.ipynb: runs ONLY the extended-protocol configurations
(leakage control A, constant-lambda sweep C, Deep CORAL D) and the extended analyses (B, C probe, A/C/D tables),
reusing the 405 finished runs of notebook5fdc16056a (version 2), attached as an input."""
import glob, os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
NEW = ["leakage_unit_split", "leakage_window_split"] + \
      [f"{s}_lamconst{t}" for s in ("within_cmapss", "cross_FD001_to_FD003") for t in ("0p1", "0p3", "1p0", "3p0")] + \
      [f"{s}_coral" for s in ("within_cmapss", "cross_FD001_to_FD003", "cross_FD003_to_FD001",
                               "cross_condition_FD001_to_FD002", "cross_condition_FD003_to_FD004")]
for n in NEW:
    assert os.path.exists(os.path.join(ROOT, "configs", f"{n}.yaml")), n
files = sorted(glob.glob(os.path.join(ROOT, "src", "pmda", "*.py"))) + sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml"))) \
    + [os.path.join(ROOT, "tests", "test_pipeline.py"), os.path.join(ROOT, "conftest.py")] \
    + [os.path.join(ROOT, "scripts", f) for f in ("run_queue.py", "status.py", "extra_analysis.py")]
k = nbf.v4.new_notebook()
k.cells = [md("# Kaggle GPU runner: extended protocol (A leakage control, C lambda sweep + probe, D Deep CORAL, B near-EOL)\n\n"
              "Inputs: the three datasets AND the output of notebook `notebook5fdc16056a` (version 2: 405 finished runs). "
              "Only the 15 new configurations are trained (135 runs); finished runs are reused unchanged. "
              "Output: `/kaggle/working/extended_results.zip`.")]
k.cells.append(code("import os\nfor d in ['src/pmda','configs','tests','scripts']: os.makedirs(f'/kaggle/working/corrected_v2/{d}', exist_ok=True)"))
for f in files:
    rel = os.path.relpath(f, ROOT)
    k.cells.append(code(f"%%writefile /kaggle/working/corrected_v2/{rel}\n" + open(f).read()))
k.cells += [
code("import glob, os, sys, subprocess, shutil\n"
     "subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'pyyaml', 'tabulate'])\n"
     "def find(pattern):\n    hits = sorted(glob.glob(pattern, recursive=True))\n    return hits[0] if hits else None\n"
     "cm_root = os.path.dirname(find('/kaggle/input/**/train_FD002.txt'))\nnv = find('/kaggle/input/**/navalplantmaintenance.csv')\n"
     "prev = find('/kaggle/input/**/results/within_cmapss')\nassert prev, 'output of notebook5fdc16056a (v2) is not attached'\n"
     "prev_results = os.path.dirname(prev); print('previous results:', prev_results, len(os.listdir(prev_results)), 'experiments')\n"
     "if not os.path.exists('/kaggle/working/results'): shutil.copytree(prev_results, '/kaggle/working/results')\n"
     "ims = find('/kaggle/input/**/ims_bearing_features.csv'); shutil.copy(ims, '/kaggle/working/ims_bearing_features.csv')\n"
     "os.environ.update(CMAPSS_ROOT=cm_root, NAVAL_CSV=nv, IMS_FEATURES='/kaggle/working/ims_bearing_features.csv')\n"
     "print({k: os.environ[k] for k in ['CMAPSS_ROOT', 'NAVAL_CSV', 'IMS_FEATURES']})\n"
     "n_done = len(glob.glob('/kaggle/working/results/**/metrics.json', recursive=True)); print('finished runs reused:', n_done)"),
code("%cd /kaggle/working/corrected_v2\n!nvidia-smi -L\n!python -m pytest -q tests 2>&1 | tail -3 | tee /kaggle/working/test_output_extended.txt"),
code("NEW = " + repr(NEW) + "\ncfgs = ' '.join(f'configs/{n}.yaml' for n in NEW)\n"
     "!python scripts/run_queue.py --configs {cfgs} --workers 4 --threads 1 --gpus 2 --deadline-hours 8 --out /kaggle/working/results > /kaggle/working/queue_extended.log 2>&1; "
     "tail -3 /kaggle/working/queue_extended.log; echo END_COUNT; grep -c '^END' /kaggle/working/queue_extended.log; echo FAILS; grep FAIL /kaggle/working/queue_extended.log | head"),
code("!PYTHONPATH=src python scripts/extra_analysis.py --results /kaggle/working/results --out /kaggle/working/reports_extended 2>&1 | grep -v '^probe' | grep -v -i warn | tail -20"),
code("!python scripts/status.py --results /kaggle/working/results --out /kaggle/working/reports_extended/RUN_STATUS.md 2>&1 | tail -3"),
code("import pandas as pd, glob\nfor f in sorted(glob.glob('/kaggle/working/reports_extended/*.csv')):\n"
     "    d = pd.read_csv(f)\n    if 'per_seed' in f and 'leakage' not in f: continue\n"
     "    print('=====', os.path.basename(f)); print(d.round(4).to_csv(index=False))"),
code("!cd /kaggle/working && cp queue_extended.log test_output_extended.txt reports_extended/ && "
     "zip -qr extended_results.zip reports_extended " + " ".join(f"results/{n}" for n in NEW) + " && ls -la extended_results.zip"),
]
nbf.write(k, os.path.join(ROOT, "notebooks", "kaggle_gpu_runner_extended.ipynb"))
print("ok", len(k.cells), "cells")
