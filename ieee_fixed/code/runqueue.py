import sys, json, itertools, os, subprocess
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/tmp/work")
FDS = ["FD001", "FD002", "FD003", "FD004"]
OUT = "/tmp/work/results_main.jsonl"
def done():
    s = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l); s.add((d["src"], d["tgt"], d["method"], d["seed"]))
    return s
def job(a):
    import torch; torch.set_num_threads(1)
    import dapm
    try: dapm.run("/tmp/data/cmapss", *a, out=OUT)
    except Exception as e: open("/tmp/work/errors.log", "a").write(f"{a} {e!r}\n")
if __name__ == "__main__":
    d = done(); jobs = []
    for seed in range(5):
        for s in FDS:
            jobs.append((s, s, "source", seed))  # in-domain reference
            for t in FDS:
                if s == t: continue
                for m in ["source", "dann", "mmd", "coral", "adda"]:
                    if (s, t, m, seed) not in d: jobs.append((s, t, m, seed))
    jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in d]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(3) as ex: list(ex.map(job, jobs))
    print("ALL DONE", flush=True)
