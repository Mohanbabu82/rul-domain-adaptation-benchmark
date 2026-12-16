"""Round-4 revision, item 8: equal-budget random hyper-parameter search for every compared arm.

  python scripts/hpo.py --trials 20 --workers 4 --gpus 2 --out results [--extra-configs C1.yaml ...]
                        [--trial-deadline-hours 7.5]

Phase 0  (optional) the fixed --extra-configs jobs (all models x seeds listed in each config).
Phase 1  For each setting S in SETTINGS and each model M in MODELS: N random trials, seed 0, written to
         results/hpo/S/M/tNN/all/M/seed0. Every model gets the SAME number of trials and the same shared
         ranges (lr, batch size, patience); method-specific weights get their own ranges (below). Trials are
         launched trial-index-major, so if the deadline stops phase 1 early every model still has the same
         number of finished trials (the selection uses only trial indices finished for ALL models of S).
Phase 2  Selection WITHOUT target labels: the trial with the lowest RMSE on the labelled SOURCE validation
         units (metrics.json 'val'). The chosen setting is re-run with seeds 0-4 as results/S_tuned/all/M/.
Writes results/hpo/trials.csv and results/hpo/chosen.csv. Target test RMSE of every trial is also stored,
for an 'oracle' bound only (never used for selection).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS = ["cross_FD001_to_FD003", "cross_FD003_to_FD001", "cross_condition_FD001_to_FD002",
            "cross_condition_FD003_to_FD004"]
MODELS = ["gru", "gru_mt", "dann", "coral", "vae_mmd"]
SEEDS = [0, 1, 2, 3, 4]


def sample(model, rng):
    lu = lambda lo, hi: float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    hp = dict(lr=lu(3e-4, 3e-3), batch_size=int(rng.choice([64, 128, 256])), patience=int(rng.choice([10, 20])),
              max_epochs=60, lambda_schedule="ganin")
    lw = {}
    if model != "gru":
        lw["health"] = lu(0.1, 3.0)
    if model == "dann":
        hp["lambda_max"] = lu(0.03, 3.0)
    if model == "coral":
        lw["coral"] = lu(1.0, 1000.0)
    if model == "vae_mmd":
        lw["mmd"] = lu(0.1, 100.0)
        lw["kl"] = lu(1e-4, 1e-1)
        lw["recon"] = 1.0
    if lw:
        hp["loss_weights"] = lw
    return hp


def run_pool(jobs, a, deadline=None, label=""):
    """jobs: list of (cmd_args, out_dir). Skips finished jobs. Returns number not launched."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), TF_CPP_MIN_LOG_LEVEL="3",
               OMP_NUM_THREADS=str(a.threads), TF_NUM_INTRAOP_THREADS=str(a.threads), TF_NUM_INTEROP_THREADS="1")
    todo = [j for j in jobs if not os.path.exists(os.path.join(j[1], "metrics.json"))]
    print(f"[{label}] {len(todo)} of {len(jobs)} jobs pending", flush=True)
    t0, running, launched = time.time(), [], 0
    while todo or running:
        if deadline is not None and time.time() - t0 > deadline * 3600 and todo:
            print(f"[{label}] DEADLINE: {len(todo)} jobs not launched", flush=True)
            left = len(todo)
            todo = []
        while todo and len(running) < a.workers:
            args, d = todo.pop(0)
            os.makedirs(d, exist_ok=True)
            jenv = dict(env)
            if a.gpus:
                jenv.update(CUDA_VISIBLE_DEVICES=str(launched % a.gpus), TF_FORCE_GPU_ALLOW_GROWTH="true")
            launched += 1
            log = open(os.path.join(d, "run.log"), "w")
            running.append((subprocess.Popen([sys.executable, "-m", "pmda.run"] + args, stdout=log,
                                             stderr=subprocess.STDOUT, env=jenv, cwd=ROOT), d, time.time()))
            print("START", d, flush=True)
        for p, d, ts in list(running):
            if p.poll() is not None:
                print("END" if p.returncode == 0 else f"FAIL({p.returncode})", d, f"{time.time() - ts:.0f}s", flush=True)
                running.remove((p, d, ts))
        time.sleep(3)
    return locals().get("left", 0)


def cfg_path(s):
    return os.path.join(ROOT, "configs", f"{s}.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--extra-configs", nargs="*", default=[])
    ap.add_argument("--trial-deadline-hours", type=float, default=None)
    ap.add_argument("--settings", nargs="*", default=SETTINGS)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sm = ["--smoke"] if a.smoke else []
    os.makedirs(os.path.join(a.out, "hpo"), exist_ok=True)

    # phase 0: fixed configurations
    jobs = []
    for c in a.extra_configs:
        cfg = yaml.safe_load(open(c))
        for seed in cfg["seeds"]:
            for m in cfg["models"]:
                jobs.append((["--config", c, "--model", m, "--seed", str(seed), "--out", a.out] + sm,
                             os.path.join(a.out, cfg["name"], "all", m, f"seed{seed}")))
    jobs.sort(key=lambda j: j[0][5])
    run_pool(jobs, a, label="fixed")

    # phase 1: trials (trial-index-major)
    rows, jobs = [], []
    for k in range(a.trials):
        for s in a.settings:
            for m in a.models:
                # deterministic, independent stream per (trial, model, setting)
                hp = sample(m, np.random.RandomState([k, MODELS.index(m), SETTINGS.index(s) if s in SETTINGS else 99]))
                name = f"hpo/{s}/{m}/t{k:02d}"
                hp_run = {**hp, "name": name}
                d = os.path.join(a.out, name, "all", m, "seed0")
                rows.append(dict(setting=s, model=m, trial=k, dir=d, hp=json.dumps(hp, sort_keys=True)))
                jobs.append((["--config", cfg_path(s), "--model", m, "--seed", "0", "--out", a.out,
                              "--hp", json.dumps(hp_run)] + sm, d))
    run_pool(jobs, a, deadline=a.trial_deadline_hours, label="trials")

    # phase 2: selection on source validation RMSE, then 5 seeds
    T = pd.DataFrame(rows)
    def met(d, key):
        f = os.path.join(d, "metrics.json")
        if not os.path.exists(f):
            return np.nan
        return json.load(open(f)).get(key, {}).get("RMSE", np.nan)
    T["val_rmse"] = [met(d, "val") for d in T.dir]
    T["test_rmse_seed0"] = [met(d, "test") for d in T.dir]
    T.to_csv(os.path.join(a.out, "hpo", "trials.csv"), index=False)
    chosen, jobs = [], []
    for s, g in T.groupby("setting"):
        done = g[g.val_rmse.notna()]
        # equal budget: only trial indices finished for EVERY model of this setting
        common = set.intersection(*[set(x.trial) for _, x in done.groupby("model")]) if len(done) else set()
        n_common = len(common)
        for m, gm in done[done.trial.isin(common)].groupby("model"):
            b = gm.loc[gm.val_rmse.idxmin()]
            o = gm.loc[gm.test_rmse_seed0.idxmin()]
            chosen.append(dict(setting=s, model=m, n_trials=n_common, trial=int(b.trial), val_rmse=b.val_rmse,
                               test_rmse_seed0=b.test_rmse_seed0, oracle_trial=int(o.trial),
                               oracle_test_rmse_seed0=o.test_rmse_seed0, hp=b.hp))
            hp = {**json.loads(b.hp), "name": f"{s}_tuned"}
            for seed in SEEDS:
                jobs.append((["--config", cfg_path(s), "--model", m, "--seed", str(seed), "--out", a.out,
                              "--hp", json.dumps(hp)] + sm, os.path.join(a.out, f"{s}_tuned", "all", m, f"seed{seed}")))
    C = pd.DataFrame(chosen)
    C.to_csv(os.path.join(a.out, "hpo", "chosen.csv"), index=False)
    print(C.drop(columns=["hp"]).round(3).to_string(), flush=True)
    jobs.sort(key=lambda j: int(j[0][5]))
    run_pool(jobs, a, label="final")


if __name__ == "__main__":
    main()
