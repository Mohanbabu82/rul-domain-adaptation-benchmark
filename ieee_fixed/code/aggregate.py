import json, sys, pandas as pd, numpy as np
def load(p): return pd.DataFrame([json.loads(l) for l in open(p)])
def main_table(p):
    d = load(p); x = d[d.src != d.tgt]
    g = x.groupby(["src", "tgt", "method"]).agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), score=("score", "mean"), h_f1=("h_f1", "mean"), dom=("dom_acc", "mean"), n=("seed", "nunique")).reset_index()
    piv = g.pivot_table(index=["src", "tgt"], columns="method", values="rmse").round(2)
    avg = x.groupby("method").agg(rmse=("rmse", "mean"), score=("score", "median"), h_acc=("h_acc", "mean"), h_f1=("h_f1", "mean"), dom_acc=("dom_acc", "mean")).round(3)
    ind = d[d.src == d.tgt].groupby("src").agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), score=("score", "mean"), n=("seed", "nunique")).round(2)
    return g, piv, avg, ind
if __name__ == "__main__":
    g, piv, avg, ind = main_table(sys.argv[1])
    print("Per-pair mean RMSE (target test set):\n", piv.to_string()); print("\nAverage over pairs:\n", avg.to_string()); print("\nIn-domain reference:\n", ind.to_string())
    print("\nseeds per cell:", g.n.min(), "-", g.n.max())
