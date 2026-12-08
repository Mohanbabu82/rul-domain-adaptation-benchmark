import sys, json, numpy as np, torch
sys.path.insert(0, "/tmp/work"); import dapm, ims, hybrid
from concurrent.futures import ProcessPoolExecutor
OUT = "/tmp/work/results_ims_hcda.jsonl"
SC = [(["T1B3", "T1B4"], "T2B1"), (["T1B3", "T1B4"], "T3B3"), (["T1B3", "T1B4", "T2B1"], "T3B3"), (["T1B3", "T1B4", "T3B3"], "T2B1"), (["T2B1"], "T1B3")]
def job(a):
    torch.set_num_threads(1); seed, (src, tgt) = a; U = ims.load_units("/tmp/zipx/out/NASA_IMS_Vibration_Features.csv")
    D = ims.scenario(U, src, tgt, seed); D["pt"] = -np.ones(len(D["Xt"]), int)  # IMS: source-validation selection only
    enc, heads, sel = hybrid.train(D, epochs=20, bs=128, seed=seed); p, h = sel["src"]
    r = dapm.metrics(p, D["yte"], h); r.pop("score"); r.update(src="+".join(src), tgt=tgt, method="hcda", seed=seed, dom_acc=dapm.domain_acc(enc, D, seed))
    open(OUT, "a").write(json.dumps(r) + "\n")
if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: list(ex.map(job, [(s, sc) for s in range(5) for sc in SC]))
    print("IMS HCDA DONE")
