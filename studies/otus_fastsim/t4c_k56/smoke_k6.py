# -*- coding: utf-8 -*-
"""Smoke test of the T4c K6 code paths on a truncated prior (single process)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code"))
import t4c_k6_run as R
import t4c_k6_common as K
import t4b_g4_common as C

t0 = time.time()
p = K.load_prior(K.ZPRIOR, "jpsi", with_weight=False)
p = {k: (np.asarray(p[k])[:30000] if k != "n" else 30000) for k in p}
sm = C.smear_prior(p, K.SEED)
k = C.kinematics(p, sm, with_gen=False)
sd = {"m_reco": k["m_reco"], "w": np.ones(k["n"]),
      "ieta": k["ieta"].astype(np.int8), "ipt": k["ipt"].astype(np.int8),
      "pt1_reco": k["pt1_reco"], "pt2_reco": k["pt2_reco"],
      "eta1_reco": k["eta1_reco"], "eta2_reco": k["eta2_reco"],
      "meta": {"kind": "ref", "state": "jpsi", "side": "noFSR", "subset": None, "n": k["n"],
               "weight_summary": K.weight_summary(np.ones(k["n"])), "inputs": []}}
spec = K.REF_STATES["jpsi"]["region"]
md = R.tier_masks(sd)
for t in R.TIERS:
    rec = R.pooled_record(sd, sd, spec, t, md[t], md[t])
    print(t, "status", rec["status"], "n", rec["n_pairs_noFSR"],
          "muA", rec["fits"]["modelA"]["noFSR"].get("mu"),
          "sigA", rec["fits"]["modelA"]["noFSR"].get("sigma"),
          "dmu", rec["dmu_over_mu"]["modelA"])
blk = R.cell_blocks_side(sd, spec)
print("cells with n>0:", sum(1 for v in blk.values() if v["n"] > 0))
blocks = [{"tag": "b%d" % i, "seed": 100 + i, "csv": "x%d.csv" % i,
           "start": i * 7500, "end": (i + 1) * 7500, "n": 7500} for i in range(4)]
bs = {"blocks": blocks, "info": {"status": "ok"}}
pairs = R.pair_map(bs, bs)
print("pairs", len(pairs))
idx = R.cell_index_map(sd)
anchor = R.load_anchor_table()
print("anchor cells", len(anchor), "e0p0 usable", R.anchor_usability(anchor.get((0, 0))))
cells = []
for ie, ip in R.CELLS:
    d = R.per_batch_deltas(sd, sd, bs, bs, idx[ie * 5 + ip], idx[ie * 5 + ip], pairs, spec)
    c = R.build_cell("jpsi", ie, ip, blk[(ie, ip)], blk[(ie, ip)], d, d, spec)
    c = R.attach_anchor_ratio(c, anchor.get((ie, ip)))
    cells.append(c)
print("cell e0p0:", json.dumps({k: cells[0][k] for k in ("label", "status", "n_noFSR",
      "n_eff_noFSR", "dmu_over_mu", "dsigma_over_sigma")}, default=str)[:1200])
print("moments e0p0:", json.dumps(cells[0]["moments"], default=str)[:600])
print("anchor e0p1:", json.dumps(cells[5].get("anchor_ratio", {}), default=str)[:600])
rec = {"label": "J/psi", "seed": 20261106, "cells": cells,
       "pooled": [R.pooled_record(sd, sd, spec, t, md[t], md[t]) for t in R.TIERS]}
summ = R.summarize_state("jpsi", cells, rec["pooled"])
print("summary:", json.dumps({k: summ[k] for k in ("cell_status_counts", "paired_err_available")}, default=str))
fig = R.make_figure("smoke", rec)
print("fig", fig, os.path.getsize(fig))
os.remove(fig)
print("smoke OK %.1fs" % (time.time() - t0))
