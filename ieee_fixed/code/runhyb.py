import sys, json, os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/tmp/work")
OUT = "/tmp/work/results_hcda.jsonl"; FDS = ["FD001", "FD002", "FD003", "FD004"]
VARIANTS = {"hcda": {}, "adv_only": {"w_mmd": 0.0}, "mmd_only": {"w_adv": 0.0}, "hcda_no_health": {"w_h": 0.0},
            "hcda_plus_cond": {"w_cond": 1.0}, "hcda_plus_consloss": {"w_cons": 0.1}}
def done():
    s = set()
    if os.path.exists(OUT):
        for l in open(OUT): d = json.loads(l); s.add((d["src"], d["tgt"], d["method"], d["seed"]))
    return s
def job(a):
    import torch; torch.set_num_threads(1); import hybrid
    s, t, v, seed = a
    try: hybrid.run("/tmp/data/cmapss", s, t, seed, variant=v, out=OUT, **VARIANTS[v])
    except Exception as e: open("/tmp/work/errors_hyb.log", "a").write(f"{a} {e!r}\n")
if __name__ == "__main__":
    d = done(); jobs = [(s, t, v, seed) for v in VARIANTS for seed in range(3) for s in FDS for t in FDS if s != t]
    jobs = [j for j in jobs if j not in d]; print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(4) as ex: list(ex.map(job, jobs))
    print("ALL DONE", flush=True)
