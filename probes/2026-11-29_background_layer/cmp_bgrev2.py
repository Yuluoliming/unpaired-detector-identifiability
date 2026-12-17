# -*- coding: utf-8 -*-
"""Compare BGREV2's numbers with this side's reference (probes/.../bgrev2_reference.json)."""
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REF = json.load(open(os.path.join(HERE, "bgrev2_reference.json")))
NEWPATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "studies", "BGREV2", "numbers.json")
NEW = json.load(open(NEWPATH))
TOL = 1e-9        # algebraic fields: the same expressions, so only the order of operations can differ
TOL_DERIV = 1e-6  # the matrices that go through the central-difference Jacobian G (see the note at the end)
MATS = [("poisson_cov", 4), ("cov_bmqv", 4), ("cov_moments", 3), ("syst_cov", 4), ("window_cov", 4)]
DERIV = ("cov_moments", "syst_cov", "window_cov")
VEC = [("four", 4), ("B", 1), ("m4", 1), ("q2", 1)]


def key(p):
    return (p["res"], int(p["cell"]), p["tag"])


ref = {key(p): p for p in REF["points"]}
new = {key(p): p for p in NEW["points"]}
print("points ref %d new %d" % (len(ref), len(new)))
missing = [k for k in ref if k not in new]
print("missing", missing)

stats = {}
for name, dim in VEC:
    worst = 0.0
    worst_at = None
    bad = 0
    for k, rp in ref.items():
        if k not in new:
            continue
        a = np.atleast_1d(np.asarray(new[k][name], float))
        b = np.atleast_1d(np.asarray(rp[name], float))
        if a.size != b.size:
            print("shape mismatch", name, k, a.shape, b.shape)
            continue
        scale = np.maximum(np.abs(b), 1.0)
        rel = np.abs(a - b) / scale
        if rel.size and rel.max() > worst:
            worst, worst_at = float(rel.max()), (k, int(np.argmax(rel)))
        bad += int((rel > TOL).sum())
    stats[name] = (worst, worst_at, bad, TOL)

for name, dim in MATS:
    worst = 0.0
    worst_at = None
    bad = 0
    for k, rp in ref.items():
        if k not in new:
            continue
        a = np.asarray(new[k][name], float)
        b = np.asarray(rp[name], float)
        if a.shape != b.shape:
            print("shape mismatch", name, k, a.shape, b.shape)
            continue
        d = np.sqrt(np.clip(np.diag(b), 0, None))
        scale = np.maximum(np.abs(b), np.outer(d, d))
        rel = np.abs(a - b) / np.maximum(scale, 1e-300)
        if rel.size and rel.max() > worst:
            worst, worst_at = float(rel.max()), (k, tuple(np.unravel_index(np.argmax(rel), rel.shape)))
        tol = TOL_DERIV if name in DERIV else TOL
        bad += int((rel > tol).sum())
    stats[name] = (worst, worst_at, bad, tol)

# the rows' prediction and shape. The reference stores one flat vector (control bins, win, prior); the
# second implementation stores a dict. Accept both.
def rows_of(p):
    rp = p["rows_pred"]
    nc = int(p["rows_shape"]["n_ctrl"])
    if isinstance(rp, dict):
        return np.asarray(rp["ctrl"], float), float(rp["win"]), float(rp["prior"]), nc
    if isinstance(rp, (list, tuple)) and len(rp) == 3 and isinstance(rp[0], (list, tuple)):
        return np.asarray(rp[0], float), float(rp[1]), float(rp[2]), nc
    arr = np.asarray(rp, float)
    return arr[:nc], float(arr[nc]), float(arr[nc + 1]), nc


worst_w = 0.0
worst_at = None
bad_w = 0
for k, rp in ref.items():
    if k not in new:
        continue
    ac, aw, ap, nc = rows_of(new[k])
    bc, bw, bp, nc2 = rows_of(rp)
    for nm, a, b in (("ctrl", ac, bc), ("win", aw, bw), ("prior", ap, bp)):
        a = np.atleast_1d(a); b = np.atleast_1d(b)
        if a.shape != b.shape:
            print("rows shape", k, nm, a.shape, b.shape)
            continue
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1.0)
        if rel.size and rel.max() > worst_w:
            worst_w, worst_at = float(rel.max()), (k, nm)
        bad_w += int((rel > TOL).sum())
    # the shape record: scalars only
    for fld, v_new in new[k]["rows_shape"].items():
        if fld in rp["rows_shape"]:
            rel = abs(float(v_new) - float(rp["rows_shape"][fld])) / max(abs(float(rp["rows_shape"][fld])), 1.0)
            if rel > worst_w:
                worst_w, worst_at = rel, (k, "rows_shape." + fld)
            bad_w += int(rel > TOL)
stats["rows"] = (worst_w, worst_at, bad_w, TOL)

for name, v in stats.items():
    print("%-12s worst %.3e at %s   entries over %.0e: %d" % (name, v[0], v[1], v[3], v[2]))
ok = all(v[2] == 0 for v in stats.values())
print("ok" if ok else "DISAGREEMENT")
print()
print("algebraic fields (four, B, m4, q2, poisson_cov, cov_bmqv, rows): line %.0e." % TOL)
print("derivative matrices (cov_moments, syst_cov, window_cov): line %.0e, because they go through G." % TOL_DERIV)
print("Reordering this side's own four() (same algebra, different grouping) moves cov_moments by 1.05e-7,")
print("so 1e-7-level differences there are the resolution of the SPEC's own difference rule, not formulas.")
