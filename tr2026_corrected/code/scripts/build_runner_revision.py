"""Generate notebooks/kaggle_gpu_runner_revision.ipynb: trains ONLY the peer-review revision configurations
(R2-01 source-only preprocessing, R2-02 ablation controls, R2-08 four extra transfers incl. Deep CORAL) and runs
scripts/revision_analysis.py against the finished runs of the earlier Kaggle notebooks (attached as inputs)."""
import glob, os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
ORIG = ["cross_FD001_to_FD003", "cross_FD003_to_FD001", "cross_condition_FD001_to_FD002", "cross_condition_FD003_to_FD004"]
PAIRS = ["cross_condition_FD002_to_FD001", "cross_condition_FD004_to_FD003", "cross_condition_FD002_to_FD004",
         "cross_condition_FD004_to_FD002"]
NEW = [f"{s}_srcnorm" for s in ORIG] + [f"{s}_ablctrl" for s in ["within_cmapss"] + ORIG] + \
      [x for p in PAIRS for x in (p, p + "_coral")]
for n in NEW:
    assert os.path.exists(os.path.join(ROOT, "configs", f"{n}.yaml")), n
files = sorted(glob.glob(os.path.join(ROOT, "src", "pmda", "*.py"))) + sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml"))) \
    + [os.path.join(ROOT, "tests", "test_pipeline.py"), os.path.join(ROOT, "conftest.py")] \
    + [os.path.join(ROOT, "scripts", f) for f in ("run_queue.py", "status.py", "extra_analysis.py", "revision_analysis.py")]
k = nbf.v4.new_notebook()
k.cells = [md("# Kaggle GPU runner: peer-review revision runs (R2-01, R2-02, R2-08)\n\n"
              "Inputs: the three datasets AND the outputs of the earlier runner notebooks (v2: 405 runs; extended: 135 runs). "
              f"Only the {len(NEW)} new configurations are trained; finished runs are reused unchanged for paired comparisons. "
              "Output: `/kaggle/working/revision_results.zip` and the printed tables.")]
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
     "for p in prev:\n    shutil.copytree(p, '/kaggle/working/results', dirs_exist_ok=True)\n"
     "for need in ['within_cmapss/all/dann', 'cross_condition_FD003_to_FD004/all/gru_mt', 'within_cmapss_coral/all/coral']:\n"
     "    print(need, 'present' if os.path.exists('/kaggle/working/results/' + need) else 'MISSING')\n"
     "print({k: os.environ[k] for k in ['CMAPSS_ROOT', 'NAVAL_CSV', 'IMS_FEATURES']})\n"
     "print('finished runs reused:', len(glob.glob('/kaggle/working/results/**/metrics.json', recursive=True)))"),
code("%cd /kaggle/working/corrected_v2\n!nvidia-smi -L\n!python -m pytest -q tests 2>&1 | tail -3 | tee /kaggle/working/test_output_revision.txt"),
code("NEW = " + repr(NEW) + "\ncfgs = ' '.join(f'configs/{n}.yaml' for n in NEW)\n"
     "!python scripts/run_queue.py --configs {cfgs} --workers 4 --threads 1 --gpus 2 --deadline-hours 10 --out /kaggle/working/results > /kaggle/working/queue_revision.log 2>&1; "
     "tail -3 /kaggle/working/queue_revision.log; echo END_COUNT; grep -c '^END' /kaggle/working/queue_revision.log; echo FAILS; grep -c FAIL /kaggle/working/queue_revision.log; grep FAIL /kaggle/working/queue_revision.log | head"),
code("!PYTHONPATH=src python scripts/revision_analysis.py --results /kaggle/working/results --out /kaggle/working/reports_revision 2>&1 | grep -v -i warn | grep -v 'z = ' | tail -20"),
code("import pandas as pd, glob\npd.set_option('display.width', 400)\nfor f in sorted(glob.glob('/kaggle/working/reports_revision/*.csv')):\n"
     "    d = pd.read_csv(f)\n    print('=====', os.path.basename(f), d.shape); print(d.round(4).to_csv(index=False))"),
code("!cd /kaggle/working && cp queue_revision.log test_output_revision.txt reports_revision/ && "
     "zip -qr revision_results.zip reports_revision " + " ".join(f"results/{n}" for n in NEW) + " && ls -la revision_results.zip"),
]
nbf.write(k, os.path.join(ROOT, "notebooks", "kaggle_gpu_runner_revision.ipynb"))
print("ok", len(k.cells), "cells", len(NEW), "configs")
