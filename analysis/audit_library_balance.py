"""Library balance check for tab:audit (App. Data validation).

Instantiation 0 has 1332 plotly images of 2800, 2.6 SD below an even split, while 1 and 2 have
1400 and 1399. This script replays the generator's rng stream (seeds 0, 1, 2, no rendering, as in
audit_line_ambiguity.py), matches every merged-manifest instance by id and data fingerprint, and
compares the libraries the sampler requested with those in the manifest. Result (2026-12-13):
350/350 matched in each instantiation, requested plotly 1332 / 1400 / 1399, identical to the
manifests, 0 fallbacks. The imbalance is what seed 0 drew. CPU only. Run from the repository root (render-equivalence/ in the working tree).
"""
import os, sys, json, math
import numpy as np
sys.path.insert(0, os.getcwd())
import rendeq_generator as G
def replay(seed, fixes):
    G.ANSWERABILITY_FIXES = bool(fixes)
    rng = np.random.default_rng(seed); out = {}
    for fam in G.PLOT_FAMILIES:
        for _ in range(50):
            diff = G.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)),
                                precision=int(rng.integers(0, 2)),
                                near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                                overlap=float(rng.uniform(0, 0.5)))
            inst = G.make_instance(rng, fam, diff, K=8)
            if G.self_check_instance(inst): continue
            out[inst.instance_id] = inst
    return out
for tag, seed in {"v4":0,"v5":1,"v6":2}.items():
    man=[json.loads(l) for l in open(f"data/rendeq_{tag}_merged/manifest.jsonl")]
    man_lib=[r2["style"].get("library") for r in man for r2 in r["renderings"]]
    fb=sum(1 for r in man for r2 in r["renderings"] if r2["style"].get("library_fallback_from"))
    pools={fx:replay(seed,fx) for fx in (False,True)}
    req=[]; nm=0; src={False:0,True:0}
    for r in man:
        inst=None
        for fx in (False,True):
            c=pools[fx].get(r["instance_id"])
            if c is not None and c.data.fingerprint()==r["data_fingerprint"]:
                inst=c; src[fx]+=1; break
        if inst is None: continue
        nm+=1; req+= [s.get("library") for s in inst.styles]
    n=len(man_lib); p=man_lib.count("plotly"); z=(p-n/2)/math.sqrt(n/4)
    print(tag, "manifest plotly", p, "/", n, f"z={z:.2f}", "fallbacks", fb, "| replay matched", nm, src, "requested plotly", req.count("plotly"), "/", len(req))
