
"""A3: trace the origin of the condition numbers 113 / 438 / 2537 used in the paper.

Definitions in play
-------------------
J            : d sigma_c / d theta   (GeV per unit theta), 20 x 4, from the numerical npz
Jtheta       : J * theta0            (the paper's "normalised" Jacobian; still GeV)
Jn           : J * theta0 / w        (log-log Jacobian, dimensionless)
C            : per-cell width covariance (diagonal)
cond(X)      : SVD condition number of X
cond(Jn C^-1/2) = sqrt(lambda_max/lambda_min of F), F = (Jn/rel)^T (Jn/rel)

Output: results/ml/cond_number_trace.json
"""

import json
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NPZ = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz"
ANA = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
SUMM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "cond_number_trace.json"

PNAMES = ("a0", "b", "s_eta", "s_phi")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cond(X):
    s = np.linalg.svd(X, compute_uv=False)
    return float(s[0] / s[-1])


def main():
    z = np.load(NPZ)
    J = z["J"]
    w = z["widths"]
    cells = z["cells"].astype(int)
    th = np.array([0.009, 3.3e-4, 3.0e-4, 1.0e-4])
    a = json.loads(ANA.read_text(encoding="utf-8"))
    Ja = np.array([c["J_analytic"] for c in a["cells"]])
    wa = np.array([c["w_analytic_MeV"] for c in a["cells"]]) / 1000.0

    s = json.loads(SUMM.read_text(encoding="utf-8"))["regions"]["jpsi"]
    ref = {}
    for sl in s["slices"]:
        ie = [0, .6, 1.2, 1.8].index(sl["abseta"][0])
        ip = [3.5, 5, 8, 15, 40].index(sl["apt"][0])
        ref[(ie, ip)] = sl
    rel = np.array([ref[(int(c[0]), int(c[1]))]["fit"]["sigma_err"] /
                    ref[(int(c[0]), int(c[1]))]["fit"]["sigma"]
                    if ref[(int(c[0]), int(c[1]))]["usable"] else 1e9 for c in cells])

    rows = []
    sources = {
        "npz": dict(J=J, w=w),
        "analytic": dict(J=Ja, w=wa),
    }
    for src, d in sources.items():
        Jx, wx = d["J"], d["w"]
        bases = {
            "mixed_J": Jx,
            "Jtheta": Jx * th[None, :],
            "loglog_Jn": Jx * th[None, :] / wx[:, None],
        }
        for cellset in ("20", "19"):
            sel = np.ones(20, bool) if cellset == "20" else (rel < 1e8)
            for fill in ("as_is", "flat_1pct", "flat_0.43"):
                rel_use = rel.copy()
                if fill == "flat_1pct":
                    rel_use = np.where(rel_use < 1e8, rel_use, 0.01)
                elif fill == "flat_0.43":
                    rel_use = np.where(rel_use < 1e8, rel_use, 0.0043)
                for em in ("none", "flat_1pct", "flat_0.43", "measured"):
                    if em == "none":
                        relv = None
                    elif em == "flat_1pct":
                        relv = np.full(sel.sum(), 0.01)
                    elif em == "flat_0.43":
                        relv = np.full(sel.sum(), 0.0043)
                    else:
                        relv = rel_use[sel]
                    for bname, B in bases.items():
                        M = B[sel]
                        c_jn = cond(M)
                        if relv is None:
                            c_a = None
                        else:
                            c_a = cond(M / relv[:, None])
                        rows.append(dict(jacobian_source=src, base=bname, cells=cellset,
                                         unusable_fill=fill, error_model=em,
                                         cond_J=round(c_jn, 3),
                                         cond_J_Cinvhalf=None if c_a is None else round(c_a, 3)))

    # hits
    def hit(target, key, rel_tol=0.01):
        best = min((r for r in rows if r[key] is not None),
                   key=lambda r: abs(r[key] - target) / target)
        ok = abs(best[key] - target) / target < rel_tol
        return dict(target=target, reproduced=bool(ok), best=best,
                    rel_diff=abs(best[key] - target) / target)

    hits = {
        "113": hit(113.0, "cond_J"),
        "438": hit(437.665, "cond_J"),
        "2537": hit(2536.7, "cond_J_Cinvhalf"),
    }
    # exact known configurations
    Jn = J * th[None, :] / w[:, None]
    known = dict(
        c113=dict(value=cond(J), config="npz J, mixed units (GeV per unit theta), 20 cells, no weighting"),
        c438=dict(value=cond(J * th[None, :]),
                  config="npz J*theta0 (GeV), 20 cells, no weighting (flat-error equivalent)"),
        c2537=dict(value=cond(Jn / np.where(rel < 1e8, rel, 0.01)[:, None]),
                   config="npz log-log Jn = J theta0 / w, measured per-cell errors for the 19 "
                          "usable cells, 1% fill for the unusable (3,4) cell, 20 rows"),
        npz_loglog_flat=dict(value=cond(Jn), config="npz log-log Jn, flat 1%, 20 cells"),
        npz_loglog_measured=dict(value=cond(Jn / rel[:, None]),
                                 config="npz log-log Jn, measured, unusable cell at 1e9 (i.e. excluded)"),
        analytic_loglog_flat=dict(value=cond(Ja * th[None, :] / wa[:, None]),
                                  config="analytic log-log, flat 1%, 20 cells"),
        analytic_loglog_measured=dict(value=cond((Ja * th[None, :] / wa[:, None]) / rel[:, None]),
                                      config="analytic log-log, measured, unusable cell at 1e9"),
    )
    doc = dict(
        meta=dict(
            task="A3 condition-number provenance: 113 / 438 / 2537",
            inputs={str(p.relative_to(ROOT)): sha(p) for p in (NPZ, ANA, SUMM)},
            definitions=dict(
                J="d sigma_c / d theta, GeV per unit theta",
                Jtheta="J * theta0, the paper's 'normalised' Jacobian (still GeV)",
                Jn="J * theta0 / w, log-log Jacobian (dimensionless)",
                cond="SVD condition number",
                cond_J_Cinvhalf="cond(Jn / rel) = sqrt(lambda_max/lambda_min of F)",
            ),
        ),
        known_configurations=known,
        hits=hits,
        grid=rows,
        interpretation=dict(
            c113="basis-dependent mixed-unit number; reproduces exactly as cond(J) with J in GeV "
                 "per unit theta. Rescaling b changes it, as the paper says.",
            c438="reproduces exactly as cond(J*theta0) (no /w), 20 cells, no error weighting. "
                 "It is NOT cond(Jn) and NOT cond(Jn C^-1/2).",
            c2537="reproduces as cond(Jn/rel) only when the unusable (3,4) cell is filled with a "
                  "flat 1% error; with the cell excluded (rel=1e9) the same quantity is 2990.4.",
            inconsistency="the paper's phrase '2537 with the measured per-cell errors, against 438 "
                          "under a flat 1%' compares two different definitions: 438 is cond(J*theta0) "
                          "while 2537 is cond(Jn C^-1/2). Under one definition, flat 1% gives 681 "
                          "(npz log-log) or 2994 (analytic log-log), and measured gives 2990 (npz) "
                          "or 4654 (analytic).",
        ),
    )
    OUT.write_text(json.dumps(doc, indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", OUT)
    print("known:", {k: round(v["value"], 3) for k, v in known.items()})
    print("hits:", {k: (v["reproduced"], v["best"]["cond_J"] if v["best"]["cond_J_Cinvhalf"] is None
                        else v["best"]["cond_J_Cinvhalf"], round(v["rel_diff"], 5))
                    for k, v in hits.items()})


if __name__ == "__main__":
    main()
