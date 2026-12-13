"""Line comparison and extremum questions: how often does the wording admit another answer?

The generator keys line comparison ("Which has the larger value, 'A' or 'B'?") and extremum
("Which category has the highest value?") questions by each series' MEAN level. The wording does not
say "on average", so where series cross a reader could compare another point. The manifests store
only the series means, so this script replays the generator (seeds 0, 1, 2, with and without the
answerability fixes, no rendering), matches instances to the merged manifests by instance id and data
fingerprint, and counts line comparison/extremum instances whose answer differs under three other
readings: the series that is larger at most x positions, the one with the largest single point, and
the one larger at the last point. Writes audit_line_ambiguity.json (instance ids and flags), which
audit_final_checks.py reads. Run from the repository root (render-equivalence/ in the working tree)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
import rendeq_generator as G

TAGS = {"v4": 0, "v5": 1, "v6": 2}


def replay(seed, fixes):
    """Same rng stream as build_dataset, without rendering. Returns {instance_id: Instance}."""
    G.ANSWERABILITY_FIXES = bool(fixes)
    rng = np.random.default_rng(seed); out = {}
    for fam in G.PLOT_FAMILIES:
        for _ in range(50):
            diff = G.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)),
                                precision=int(rng.integers(0, 2)),
                                near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                                overlap=float(rng.uniform(0, 0.5)))
            inst = G.make_instance(rng, fam, diff, K=8)
            if G.self_check_instance(inst):
                continue
            out[inst.instance_id] = inst
    return out


res = {"instances": {}, "counts": {}}
for tag, seed in TAGS.items():
    man = [json.loads(l) for l in open(f"data/rendeq_{tag}_merged/manifest.jsonl")]
    pool = {}
    for fx in (False, True):
        pool.update({k: v for k, v in replay(seed, fx).items() if k not in pool})
    n_line = n_match = 0
    for r in man:
        if r["family"] != "line" or r["question"]["qtype"] not in ("comparison", "extremum"):
            continue
        n_line += 1
        inst = pool.get(r["instance_id"])
        if inst is None or inst.data.fingerprint() != r["data_fingerprint"]:
            continue
        n_match += 1
        V = np.asarray(inst.data.values, float); labs = list(inst.data.labels)
        key = r["answer"]["value"]
        if r["question"]["qtype"] == "comparison":
            a, b = r["question"]["params"]["a"], r["question"]["params"]["b"]
            ia, ib = labs.index(a), labs.index(b); sub = [ia, ib]
            pick = lambda score: labs[sub[int(np.argmax([score[i] for i in sub]))]]
            most = labs[ia] if (V[ia] > V[ib]).sum() > (V[ib] > V[ia]).sum() else (
                labs[ib] if (V[ib] > V[ia]).sum() > (V[ia] > V[ib]).sum() else None)
            alt = dict(most_points=most, max_point=pick(V.max(axis=1)), last_point=pick(V[:, -1]))
            cross = bool(((V[ia] - V[ib]) > 0).any() and ((V[ia] - V[ib]) < 0).any())
        else:
            want_max = r["question"]["params"]["which"] == "max"
            f = np.argmax if want_max else np.argmin
            win = f(V, axis=0)                        # winning series at each x
            cnt = np.bincount(win, minlength=len(labs))
            most = labs[int(np.argmax(cnt))] if (cnt == cnt.max()).sum() == 1 else None
            alt = dict(most_points=most,
                       max_point=labs[int(f(V.max(axis=1) if want_max else V.min(axis=1)))],
                       last_point=labs[int(f(V[:, -1]))])
            cross = bool(len(set(win.tolist())) > 1)
        differs = {k: (v is not None and v.strip().lower() != key.strip().lower()) for k, v in alt.items()}
        res["instances"][f"{tag}:{r['instance_id']}"] = dict(qt=r["question"]["qtype"], key=key, alt=alt,
                                                              crossing=cross, differs=differs,
                                                              any_differs=any(differs.values()))
    res["counts"][tag] = dict(line_cmp_ext=n_line, matched=n_match)
    print(f"{tag}: line comparison/extremum {n_line}, replay matched {n_match}")

I = res["instances"]
for k in ("most_points", "max_point", "last_point"):
    res["counts"][f"differs_{k}"] = sum(v["differs"][k] for v in I.values())
res["counts"]["any_differs"] = sum(v["any_differs"] for v in I.values())
res["counts"]["crossing"] = sum(v["crossing"] for v in I.values())
res["counts"]["total"] = len(I)
print(json.dumps(res["counts"], indent=1))
json.dump(res, open(os.path.join(HERE, "audit_line_ambiguity.json"), "w"), indent=1)
