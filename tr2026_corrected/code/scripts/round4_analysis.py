"""Round-4 revision analyses (items 7-10), from finished runs only.

  PYTHONPATH=src python scripts/round4_analysis.py --results RESULTS --out OUT

R4_lambda_at_stop.csv       item 7: realized GRL coefficient of every GRU-DANN run (Ganin schedule): epochs run,
                            selected (best-validation) epoch, lambda at the selected epoch and at the last epoch.
R4_hpo_trials.csv / R4_hpo_chosen.csv   item 8: every trial and the source-validation choice (copied from hpo/).
R4_tuned_models.csv         item 8/9: tuned arms (5 seeds) next to the untuned arms of the main protocol.
R4_tuned_contrasts.csv      item 8/9: paired contrasts inside the tuned arm (all windows + RUL<=30), TOST +-2 cycles.
R4_vae_default_contrasts.csv item 9: untuned VAE-MMD vs the untuned main-protocol models.
R4_srccond_models.csv / R4_srccond_contrasts.csv  item 10: FD002<->FD004 with source-only per-condition statistics.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_analysis import EOL, add_holm, contrast, get, model_row  # noqa: E402

ORIG = ["cross_FD001_to_FD003", "cross_FD003_to_FD001", "cross_condition_FD001_to_FD002",
        "cross_condition_FD003_to_FD004"]
SRCC = ["cross_condition_FD002_to_FD004", "cross_condition_FD004_to_FD002"]


def part_lambda(res, out):
    rows = []
    for h in glob.glob(os.path.join(res, "**", "dann", "seed*", "history.csv"), recursive=True):
        d = os.path.dirname(h)
        try:
            cfg = json.load(open(os.path.join(d, "config_resolved.json")))
            H = pd.read_csv(h)
        except Exception:  # noqa: BLE001
            continue
        if cfg.get("smoke") or H.empty or cfg.get("lambda_schedule", "ganin") != "ganin":
            continue
        b = H.loc[H.val_rmse.idxmin()]
        rel = os.path.relpath(d, res)
        exp = rel.split(os.sep + "all" + os.sep)[0] if os.sep + "all" + os.sep in rel else rel.split(os.sep)[0]
        lm = float(cfg.get("lambda_max", 1.0))
        rows.append(dict(experiment=exp, group="hpo_trial" if exp.startswith("hpo") else exp, seed=cfg.get("seed"),
                         lambda_max=lm, max_epochs=cfg["max_epochs"], patience=cfg["patience"],
                         epochs_run=int(H.epoch.max()), best_epoch=int(b.epoch),
                         lambda_at_best=float(b.lambda_end), lambda_at_stop=float(H.lambda_end.iloc[-1]),
                         frac_of_max_at_best=float(b.lambda_end) / lm if lm > 0 else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(f"{out}/R4_lambda_runs.csv", index=False)
    if R.empty:
        return
    S = R.groupby("group").agg(n_runs=("seed", "size"), epochs_run_median=("epochs_run", "median"),
                               epochs_run_min=("epochs_run", "min"), epochs_run_max=("epochs_run", "max"),
                               best_epoch_median=("best_epoch", "median"), best_epoch_min=("best_epoch", "min"),
                               best_epoch_max=("best_epoch", "max"),
                               frac_at_best_median=("frac_of_max_at_best", "median"),
                               frac_at_best_min=("frac_of_max_at_best", "min"),
                               share_best_below_0p9=("frac_of_max_at_best", lambda x: float((x < 0.9).mean())),
                               share_best_below_0p5=("frac_of_max_at_best", lambda x: float((x < 0.5).mean())))
    S.reset_index().to_csv(f"{out}/R4_lambda_at_stop.csv", index=False)


def part_hpo(res, out):
    for f in ("trials.csv", "chosen.csv"):
        p = os.path.join(res, "hpo", f)
        if os.path.exists(p):
            shutil.copy(p, f"{out}/R4_hpo_{f}")
    rows, cons = [], []
    for st in ORIG:
        T = {}
        for m in ["gru", "gru_mt", "dann", "coral", "vae_mmd"]:
            r = get(res, st + "_tuned", m)
            if r is not None:
                T[m] = r
                rows.append(model_row(r, st, m, "tuned (20 trials, source-val selection)"))
        U = {m: get(res, st, m) for m in ["gru", "gru_mt", "dann"]}
        U["coral"] = get(res, st + "_coral", "coral")
        U["vae_mmd"] = get(res, st + "_vaemmd", "vae_mmd")
        for m, r in U.items():
            if r is not None:
                rows.append(model_row(r, st, m, "untuned (fixed defaults)"))
        for a_, b_ in [("dann", "gru_mt"), ("coral", "gru_mt"), ("vae_mmd", "gru_mt"), ("gru_mt", "gru"),
                       ("dann", "gru"), ("vae_mmd", "dann")]:
            if a_ in T and b_ in T:
                cons.append(contrast(T[a_], T[b_], f"{a_} - {b_}", st))
        for a_, b_ in [("dann", "gru_mt"), ("vae_mmd", "gru_mt")]:
            if a_ in T and b_ in T:
                cons.append(contrast(T[a_], T[b_], f"{a_} - {b_}", st, sel=EOL[0], sel_name=EOL[1]))
        for m in T:  # tuning effect per model: tuned - untuned
            if U.get(m) is not None:
                cons.append(contrast(T[m], U[m], f"{m}: tuned - untuned", st))
    pd.DataFrame(rows).to_csv(f"{out}/R4_tuned_models.csv", index=False)
    add_holm(pd.DataFrame(cons)).to_csv(f"{out}/R4_tuned_contrasts.csv", index=False)
    cons = []
    for st in ORIG:
        v = get(res, st + "_vaemmd", "vae_mmd")
        for b_ in ["gru_mt", "dann", "gru"]:
            r = get(res, st, b_)
            if v is not None and r is not None:
                cons.append(contrast(v, r, f"vae_mmd - {b_}", st))
    add_holm(pd.DataFrame(cons)).to_csv(f"{out}/R4_vae_default_contrasts.csv", index=False)


def part_srccond(res, out):
    rows, cons = [], []
    for st in SRCC:
        A, M = {}, {}
        for m in ["const", "ridge", "gru", "gru_mt", "dann_l0", "dann", "coral", "vae_mmd"]:
            r = get(res, st + "_srccond", m)
            if r is not None:
                A[m] = r
                rows.append(model_row(r, st, m, "source-only per-condition statistics"))
            mm = get(res, st + "_coral", "coral") if m == "coral" else get(res, st, m)
            if mm is not None and m != "vae_mmd":
                M[m] = mm
                rows.append(model_row(mm, st, m, "main (source + unlabelled target statistics)"))
        for a_, b_ in [("dann", "gru_mt"), ("coral", "gru_mt"), ("vae_mmd", "gru_mt"), ("dann", "dann_l0"),
                       ("gru_mt", "gru"), ("dann", "gru")]:
            if a_ in A and b_ in A:
                cons.append(contrast(A[a_], A[b_], f"{a_} - {b_}", st + "_srccond"))
        for m in A:
            if m in M:
                cons.append(contrast(A[m], M[m], f"{m}: source-only - target statistics", st))
    pd.DataFrame(rows).to_csv(f"{out}/R4_srccond_models.csv", index=False)
    add_holm(pd.DataFrame(cons)).to_csv(f"{out}/R4_srccond_contrasts.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    part_lambda(a.results, a.out)
    part_hpo(a.results, a.out)
    part_srccond(a.results, a.out)
    print("written:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
