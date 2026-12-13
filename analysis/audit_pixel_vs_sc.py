#!/usr/bin/env python3
"""Integrity audit (2026-12-07): does the mode over the mild pixel arm add accuracy over sampling
self-consistency (SC)? Backs the Related Work sentence that our pixel control agrees with Zheng and Kurban
(pixel perturbations add nothing over decoding resamples for selecting answers). CPU only, no inference.
Uses the paper's own rules via recompute_merged.py's head: pixel-mode correctness is the RM rule over the
eight mild augmentations of rendering 0, SC is RM's rule over the eight temperature-0.7 samples, and both are
compared per instance with a cluster bootstrap (seed 42). Writes analysis/audit_pixel_vs_sc.json.
Run from the repository root:
  MODELS="7b 3b internvl m4 q32" NB=2000 python3 analysis/audit_pixel_vs_sc.py
"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NB", "2000")
src = open(os.path.join(HERE, "recompute_merged.py")).read()
exec(compile(src[:src.index("# ------------------------------------------------------------------------------ N. counts")], "head", "exec"))

OUT = {"meta": dict(NB=NB, models=MODELS)}
for m in MODELS:
    g = {r["pid"]: r for r in PIX[m]}
    rr = [dict(pid=r["pid"], rmaug=g[r["pid"]]["y"], sc=r["sc"], y0=r["y0"])
          for r in P[m] if r["pid"] in g and r["has_bl"]]
    OUT[m] = dict(n=len(rr), pixel_mode=float(np.mean([r["rmaug"] for r in rr])),
                  sc=float(np.mean([r["sc"] for r in rr])),
                  pixel_minus_sc=dM(rr, "rmaug", "sc"), pixel_minus_r0=dM(rr, "rmaug", "y0"))
    print(f"{MN[m]:14s} N={len(rr)} pixel mode {OUT[m]['pixel_mode']:.3f} SC {OUT[m]['sc']:.3f} "
          f"pixel-SC {fmt(OUT[m]['pixel_minus_sc'])} | pixel-r0 {fmt(OUT[m]['pixel_minus_r0'])}")
json.dump(OUT, open(os.path.join(HERE, "audit_pixel_vs_sc.json"), "w"), indent=1, default=float)
