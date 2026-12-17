r"""Smoke test for the T4b G4 helpers on the no-FSR J/psi prior only (no FSR npz needed)."""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

import t4b_g4_common as C  # noqa: E402
import t4b_g4_run as R  # noqa: E402

spec = C.REGIONS["jpsi"]
p = C.load_npz_prior(R.ZPRIOR, "jpsi")
sm = C.smear_prior(p, C.DEFAULT_SEED)
kin = C.kinematics(p, sm)
print("n", p["n"], "flags", C.flags_summary(sm["flags"]))
print("m_reco median %.6f  m_gen median %.6f" % (np.median(kin["m_reco"]), np.median(kin["m_gen"])))
print("m_reco p1/p99", np.percentile(kin["m_reco"], [1, 99]))

cells = []
for ieta in range(len(C.ETA_EDGES) - 1):
    for ipt in range(1, len(C.PT_EDGES) - 1):
        sel = np.flatnonzero((kin["ieta"] == ieta) & (kin["ipt"] == ipt))
        c = C.histogram_1d(kin["m_reco"][sel], spec)
        fa = C.fit_model_a(c, spec, "smoke")
        fb = C.fit_model_b(c, spec, "smoke")
        print("e%d p%d n=%d nw=%d A(conv=%s mu=%s sig=%s) B(conv=%s mu=%s sig=%s)"
              % (ieta, ipt, sel.size, fa["n_window"], fa["converged"],
                 fa.get("mu"), fa.get("sigma"), fb["converged"], fb.get("mu"), fb.get("sigma")))
        ab_lo, ab_hi, pt_lo, pt_hi = C.cell_bounds(ieta, ipt)
        cells.append({
            "ieta": ieta, "ipt": ipt,
            "abseta": [ab_lo, ab_hi], "apt": [pt_lo, pt_hi],
            "n_gen_noFSR": int(sel.size), "n_gen_FSR": int(sel.size),
            "fits": {"modelA": {"noFSR": fa, "FSR": fa}, "modelB": {"noFSR": fb, "FSR": fb}},
            "dmu_over_mu": {"modelA": C.relative(fa, fa, "mu"), "modelB": C.relative(fb, fb, "mu")},
            "dsigma_over_sigma": {"modelA": C.relative(fa, fa, "sigma"),
                                  "modelB": C.relative(fb, fb, "sigma")},
        })

anchor = R.build_anchor(cells)
print("anchor cells", len(anchor["cells"]))
print("anchor[0]", json.dumps(anchor["cells"][0])[:500])
png = R.make_figure("jpsi_smoke", cells, os.path.join(R.WORK, "smoke_fig.png"))
print("figure", png, os.path.getsize(png))

doc = {"cells": cells, "anchor": anchor, "flags": C.flags_summary(sm["flags"])}
path = os.path.join(R.WORK, "smoke.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(C.json_clean(doc), f, indent=1)
print("wrote", path)
print("SMOKE_OK")
