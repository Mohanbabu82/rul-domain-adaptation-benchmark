"""Post-hoc dump of archived predictions (no training, no new model).

Reads the archived run folders of the two finished Kaggle runs (attached as notebook inputs) and prints
compact CSV tables so that per-engine error distributions, per-seed RMSE and per-model conformal coverage
can be transcribed for the manuscript figures. Every printed block is followed by its MD5 so the
transcription can be checked.

Provenance code for everything printed here: P (post-hoc analysis of archived predictions).
"""
import glob, hashlib, io, os, re, sys
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else "/kaggle/input"   # in a Jupyter kernel argv[1] is "-f"
SETTINGS = ["within_cmapss", "cross_FD001_to_FD003", "cross_FD003_to_FD001",
            "cross_condition_FD001_to_FD002", "cross_condition_FD003_to_FD004"]
MODELS = ["const", "ridge", "gru", "lstm", "gru_mt", "dann_l0", "dann", "coral"]


def emit(name, df):
    buf = io.StringIO(); df.to_csv(buf, index=False); txt = buf.getvalue()
    print(f"===== {name}"); print(txt, end=""); print(f"##### md5 {name} {hashlib.md5(txt.encode()).hexdigest()}")


# ---- discovery: plain files (os.walk follows symlinks) AND members of any .zip archive
import zipfile
print("input tree (depth<=3):")
for dp, dn, fn in os.walk(ROOT, followlinks=True):
    depth = dp[len(ROOT):].count(os.sep)
    if depth <= 3:
        print("  ", dp, "| dirs:", sorted(dn)[:8], "| files:", sorted(fn)[:6])
FILES, ZIPS = [], []
for dp, dn, fn in os.walk(ROOT, followlinks=True):
    for f in fn:
        p = os.path.join(dp, f)
        if f.endswith(".zip"):
            ZIPS.append(p)
        FILES.append(p)
print("n files", len(FILES), "zips", ZIPS)
SRC = [(p, None) for p in FILES]
for z in ZIPS:
    try:
        SRC += [(z, n) for n in zipfile.ZipFile(z).namelist()]
    except Exception as ex:
        print("bad zip", z, ex)
_ZF = {}
def read_csv(src):
    path, member = src
    if member is None:
        return pd.read_csv(path)
    zf = _ZF.setdefault(path, zipfile.ZipFile(path))
    return pd.read_csv(io.BytesIO(zf.read(member)))
pat = re.compile(r"(?:^|/)results/([^/]+)/([^/]+)/([^/]+)/seed(\d+)/predictions_test\.csv$")
runs = {}
for src in SRC:
    name = (src[1] if src[1] is not None else src[0]).replace(os.sep, "/")
    m_ = pat.search(name)
    if not m_:
        continue
    exp, fold, model, seed = m_.group(1), m_.group(2), m_.group(3), int(m_.group(4))
    base = re.sub(r"_coral$", "", exp)
    if base not in SETTINGS or model not in MODELS or fold != "all":
        continue
    runs.setdefault((base, model), {})
    runs[(base, model)].setdefault(seed, src)          # first copy wins (identical files in both inputs)
print("found", {k: len(v) for k, v in sorted(runs.items())})

wide, per_seed = [], []
for st in SETTINGS:
    W = None
    for m in MODELS:
        if (st, m) not in runs:
            continue
        P = [read_csv(runs[(st, m)][s]) for s in sorted(runs[(st, m)])]
        P = [p[p.mask_y > 0].sort_values("unit").reset_index(drop=True) for p in P]
        keys = P[0].unit.tolist()
        assert all(p.unit.tolist() == keys for p in P), (st, m, "test keys differ across seeds")
        for s, p in zip(sorted(runs[(st, m)]), P):
            per_seed.append(dict(setting=st, model=m, seed=s, n_units=len(p),
                                 RMSE=float(np.sqrt(((p.pred - p.target) ** 2).mean()))))
        ens = P[0][["unit", "target"]].copy(); ens[m] = np.mean([p.pred.values for p in P], axis=0)
        if W is None:
            W = ens
        else:
            assert W.unit.tolist() == ens.unit.tolist() and np.allclose(W.target, ens.target), (st, m, "test set differs")
            W[m] = ens[m]
    if W is None:
        print("MISSING setting", st); continue
    W.insert(0, "setting", st)
    wide.append(W)

S = pd.DataFrame(per_seed)
chk = []
for W in wide:
    for m in [c for c in W.columns if c in MODELS]:
        chk.append(dict(setting=W.setting.iloc[0], model=m, n_units=len(W),
                        RMSE_ensemble=round(float(np.sqrt(((W[m] - W.target) ** 2).mean())), 4)))
emit("P_check_ensemble_rmse.csv", pd.DataFrame(chk))
G = S.groupby(["setting", "model"]).RMSE.agg(n_seeds="count", seed_mean="mean", seed_sd=lambda x: x.std(ddof=1)).reset_index()
emit("P_per_seed_rmse_summary.csv", G.round(4))
emit("P_per_seed_rmse.csv", S.round(4))
for W in wide:
    E = W.copy()
    for m in [c for c in E.columns if c in MODELS]:
        E[m] = (E[m] - E.target).round(2)            # signed error, cycles
    E["target"] = E.target.round(1)
    emit(f"P_signed_error_{W.setting.iloc[0]}.csv", E)

# per-model split-conformal coverage written by analyze.py in the v2 run
cs = [src for src in SRC if (src[1] or src[0]).replace(os.sep, "/").endswith("uncertainty/conformal_summary.csv")]
print("conformal files", cs)
if cs:
    C = read_csv(cs[0])
    C = C[(C.method == "split conformal") & (np.isclose(C.nominal, 0.9))]
    emit("P_conformal_split_090.csv", C.round(4))
