import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
m = pd.DataFrame([json.loads(l) for l in open("/tmp/work/results_main.jsonl")]); m = m[(m.src != m.tgt) & m.seed.isin([0, 1, 2])]
g = m.groupby(["src", "tgt", "method"]).rmse.mean().unstack()
imp = {k: (g["source"] - g[k]).values for k in ["adda", "coral", "mmd", "dann"]}
names = {"adda": "ADDA", "coral": "Deep CORAL", "mmd": "MMD", "dann": "DANN"}
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.axhline(0, color="k", lw=0.8)
ax.boxplot([imp[k] for k in imp], tick_labels=[names[k] for k in imp], widths=0.5, showmeans=True, meanprops=dict(marker="^", markerfacecolor="tab:red", markeredgecolor="tab:red", markersize=5))
for i, k in enumerate(imp): ax.scatter(np.full(12, i + 1) + np.random.RandomState(0).uniform(-.12, .12, 12), imp[k], s=8, alpha=.6, color="tab:blue")
ax.set_ylabel("RMSE reduction vs. source-only\n(cycles; higher is better)", fontsize=8); ax.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig("/tmp/paper/figs/improvement_box.pdf"); print({k: round(float(np.mean(v)), 2) for k, v in imp.items()})
