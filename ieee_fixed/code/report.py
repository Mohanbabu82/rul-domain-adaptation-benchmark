import json, sys, pandas as pd, numpy as np
L = lambda p: pd.DataFrame([json.loads(l) for l in open(p)])
m = L("/tmp/work/results_main.jsonl"); m = m[m.seed.isin([0, 1, 2])]
x = m[m.src != m.tgt]; order = ["source", "adda", "coral", "mmd", "dann"]; names = dict(source="Source-only", adda="ADDA", coral="Deep CORAL", mmd="MMD", dann="DANN (ours)")
g = x.groupby(["src", "tgt", "method"]).rmse.agg(["mean", "std"])
rows = []
for (s, t), _ in x.groupby(["src", "tgt"]):
    best = min(g.loc[(s, t, k), "mean"] for k in order)
    r = {"Transfer": f"{s}→{t}"}
    for k in order:
        mu, sd = g.loc[(s, t, k)]; cell = f"{mu:.2f} ± {sd:.2f}"; r[names[k]] = f"**{cell}**" if mu == best else cell
    rows.append(r)
T1 = pd.DataFrame(rows)
avg = x.groupby("method").agg(RMSE=("rmse", "mean"), MAE=("mae", "mean"), Score_median=("score", "median"), Health_acc=("h_acc", "mean"), Health_macroF1=("h_f1", "mean"), Domain_acc=("dom_acc", "mean")).loc[order].rename(index=names).round(3)
wins = x.groupby(["src", "tgt", "method"]).rmse.mean().unstack().idxmin(1).value_counts().rename(index=names)
ind = m[m.src == m.tgt].groupby("src").agg(RMSE=("rmse", "mean"), sd=("rmse", "std"), Score=("score", "mean")).round(2)
a = L("/tmp/work/results_ablation.jsonl")
pairs = [("FD001", "FD002"), ("FD001", "FD004"), ("FD003", "FD001")]
mm = x[x.method.isin(["dann", "source"]) & x.apply(lambda r: (r.src, r.tgt) in pairs, axis=1)].copy(); mm["variant"] = mm.method.map({"dann": "full", "source": "source_only"})
ab = pd.concat([a, mm]).groupby("variant").agg(RMSE=("rmse", "mean"), Score_median=("score", "median"), Health_macroF1=("h_f1", "mean"), Domain_acc=("dom_acc", "mean")).round(3)
ab = ab.loc[["full", "no_health", "wda_0_3", "wda_3", "nonorm_dann", "nonorm_source", "source_only"]].rename(index=dict(full="DANN (full)", no_health="DANN without health head", wda_0_3="DANN, DA weight 0.3", wda_3="DANN, DA weight 3", nonorm_dann="DANN without per-condition normalisation", nonorm_source="Source-only without per-condition normalisation", source_only="Source-only"))
i = L("/tmp/work/results_ims.jsonl"); io = ["source", "coral", "mmd", "dann"]
gi = i.groupby(["src", "tgt", "method"]).rmse.agg(["mean", "std"]); ri = []
for (s, t), _ in i.groupby(["src", "tgt"]):
    best = min(gi.loc[(s, t, k), "mean"] for k in io); r = {"Source → Target": f"{s} → {t}"}
    for k in io:
        mu, sd = gi.loc[(s, t, k)]; c = f"{mu:.2f} ± {sd:.2f}"; r[names[k]] = f"**{c}**" if mu == best else c
    ri.append(r)
TI = pd.DataFrame(ri); ai = i.groupby("method").agg(RMSE=("rmse", "mean"), MAE=("mae", "mean"), Domain_acc=("dom_acc", "mean")).loc[io].rename(index=names).round(3)
out = sys.argv[1]
for n, df in dict(table_cmapss_rmse=T1, table_cmapss_average=avg, table_in_domain=ind, table_ablation=ab, table_ims_rmse=TI, table_ims_average=ai).items(): df.to_csv(f"{out}/{n}.csv")
md = lambda df, idx=False: df.to_markdown(index=idx)
print("T1\n" + md(T1)); print("\nAVG\n" + md(avg, True)); print("\nWINS", wins.to_dict()); print("\nIND\n" + md(ind, True)); print("\nABL\n" + md(ab, True)); print("\nIMS\n" + md(TI)); print("\nIMSAVG\n" + md(ai, True))
