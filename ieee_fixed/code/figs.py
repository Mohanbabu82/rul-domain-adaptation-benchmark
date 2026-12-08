"""Paper figures: t-SNE of source/target features (source-only vs DANN) and predicted vs true RUL on the target test set."""
import sys, json, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/tmp/work"); import dapm
from sklearn.manifold import TSNE
def fig_pair(root, src, tgt, outdir, seed=0):
    torch.set_num_threads(2); D = dapm.build_pair(root, src, tgt, seed=seed); rng = np.random.RandomState(0)
    i_s = rng.choice(len(D["Xs"]), 1500, False); i_t = rng.choice(len(D["Xt"]), 1500, False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2)); fig2, ax2 = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for k, m in enumerate(["source", "dann"]):
        enc, heads, _ = dapm.train(D, m, seed=seed)
        with torch.no_grad():
            enc.eval(); f = enc(torch.from_numpy(np.concatenate([D["Xs"][i_s], D["Xt"][i_t]]))).numpy()
        e = TSNE(2, random_state=0, init="pca").fit_transform(f)
        ax[k].scatter(*e[:1500].T, s=3, alpha=.5, label=f"Source {src}", c="#1f77b4"); ax[k].scatter(*e[1500:].T, s=3, alpha=.5, label=f"Target {tgt}", c="#d62728")
        ax[k].set_title({"source": "Source-only", "dann": "DANN"}[m]); ax[k].set_xticks([]); ax[k].set_yticks([]); ax[k].legend(markerscale=4, fontsize=8)
        p, _ = dapm.predict(enc, heads, D["Xte"]); p = np.clip(p, 0, 125); o = np.argsort(D["yte"])
        ax2[k].plot(D["yte"][o], "k-", lw=1.5, label="True RUL"); ax2[k].plot(p[o], ".", ms=4, label="Predicted")
        ax2[k].set_title(f'{ {"source": "Source-only", "dann": "DANN"}[m]}: RMSE {np.sqrt(np.mean((p - D["yte"])**2)):.2f}'); ax2[k].set_xlabel("Test engine (sorted by true RUL)"); ax2[k].legend(fontsize=8)
    ax2[0].set_ylabel("RUL (cycles)")
    fig.tight_layout(); fig.savefig(f"{outdir}/tsne_{src}_to_{tgt}.png", dpi=200); fig2.tight_layout(); fig2.savefig(f"{outdir}/rul_pred_{src}_to_{tgt}.png", dpi=200)
if __name__ == "__main__":
    fig_pair("/tmp/data/cmapss", sys.argv[1], sys.argv[2], sys.argv[3])
