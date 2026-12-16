"""Run every (config, model, seed[, fold]) job listed by the configs, N in parallel, resumable.

  python scripts/run_queue.py --configs configs/within_cmapss.yaml configs/cross_FD001_to_FD003.yaml \
      --workers 2 --out results [--threads 2] [--seeds 0 1 2] [--models gru dann]

A job is skipped when its metrics.json already exists, so the queue can be restarted at any time.
Jobs are ordered seed-major so that every completed seed covers all models (paired comparisons).
"""
import argparse
import os
import subprocess
import sys
import time

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="+", required=True)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--out", default="results")
ap.add_argument("--seeds", nargs="*", type=int)
ap.add_argument("--models", nargs="*")
ap.add_argument("--gpus", type=int, default=0, help="number of GPUs; job k runs on GPU k %% gpus (memory growth on)")
ap.add_argument("--deadline-hours", type=float, default=None,
                help="stop LAUNCHING new jobs after this many hours (running jobs finish); unlaunched jobs stay pending")
a = ap.parse_args()

jobs = []
for c in a.configs:
    cfg = yaml.safe_load(open(c))
    folds = cfg.get("folds", [None])
    for seed in (a.seeds if a.seeds is not None else cfg["seeds"]):
        for fold in folds:
            for m in (a.models or cfg["models"]):
                if a.models and m not in cfg["models"]:
                    continue
                d = os.path.join(a.out, cfg["name"], fold or "all", m, f"seed{seed}")
                if not os.path.exists(os.path.join(d, "metrics.json")):
                    jobs.append((c, m, seed, fold, d))
# seed-major over ALL configs: if the run is cut short, every completed seed covers every experiment
jobs.sort(key=lambda j: j[2])
print(f"{len(jobs)} jobs pending", flush=True)
T0 = time.time()
launched = 0
env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"),
           TF_CPP_MIN_LOG_LEVEL="3", OMP_NUM_THREADS=str(a.threads),
           TF_NUM_INTRAOP_THREADS=str(a.threads), TF_NUM_INTEROP_THREADS="1")
running = []
while jobs or running:
    if a.deadline_hours is not None and time.time() - T0 > a.deadline_hours * 3600 and jobs:
        print(f"DEADLINE reached: {len(jobs)} jobs left PENDING (not launched)", flush=True)
        jobs = []
    while jobs and len(running) < a.workers:
        c, m, seed, fold, d = jobs.pop(0)
        os.makedirs(d, exist_ok=True)
        cmd = [sys.executable, "-m", "pmda.run", "--config", c, "--model", m, "--seed", str(seed), "--out", a.out]
        if fold:
            cmd += ["--fold", fold]
        log = open(os.path.join(d, "run.log"), "w")
        jenv = dict(env)
        if a.gpus:
            jenv.update(CUDA_VISIBLE_DEVICES=str(launched % a.gpus), TF_FORCE_GPU_ALLOW_GROWTH="true")
        launched += 1
        running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=jenv), d, time.time()))
        print("START", d, flush=True)
    for p, d, t0 in list(running):
        if p.poll() is not None:
            print("END" if p.returncode == 0 else f"FAIL({p.returncode})", d, f"{time.time() - t0:.0f}s", flush=True)
            running.remove((p, d, t0))
    time.sleep(5)
