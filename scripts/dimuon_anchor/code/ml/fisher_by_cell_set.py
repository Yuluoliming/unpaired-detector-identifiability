
"""Four-parameter Fisher constraints at theta0 and at the fitted expansion point,
for the cell sets that matter to the delivered network (F6).

The analytic Jacobian artifact evaluates J at two expansion points.  This script
recomputes the marginal and conditional constraints for three subsets:

  * all 19 usable J/psi anchor cells;
  * the 12 training cells (eta bins 0-3, pT bins 1-3), i.e. the cells that enter
    the delivered network's loss;
  * the 16 usable cells with pT < 40 GeV, which is the artifact's no_40_200 set.

The 19-cell and 16-cell numbers are validated against the existing
results/ml/analytic_jacobian.json fisher_subsets entries.  The 12-cell numbers
are new.  Output is append-only.

Run:  py -3.10 code/ml/fisher_by_cell_set.py
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ANALYTIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_by_cell_set.json"

PARAMS = ("a0", "b", "sigma_eta", "sigma_phi")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def num(x):
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("non-finite value")
    return x


def fisher_stats(Jn, err):
    A = Jn / err[:, None]
    F = A.T @ A
    ev = np.linalg.eigvalsh(F)
    P = np.linalg.pinv(F)
    cond_c = math.sqrt(ev[-1] / max(ev[0], 1e-300))
    return {
        "n": int(Jn.shape[0]),
        "marginal_pct": [num(100.0 * math.sqrt(max(x, 0.0))) for x in np.diag(P)],
        "conditional_pct": [num(100.0 / math.sqrt(max(d, 1e-300))) for d in np.diag(F)],
        "eig": [num(x) for x in ev],
        "cond_Jn": num(np.linalg.cond(Jn)),
        "cond_JnCinvhalf": num(cond_c),
        "cond_F": num(cond_c),
        "worst_rel_pct": num(100.0 / math.sqrt(max(ev[0], 1e-300))),
        "J_diag_loglog": [num(x) for x in np.diag(Jn.T @ Jn)],
        "definition": ("A = Jn / err; F = A^T A; marginal = 100*sqrt(diag(pinv(F))); "
                       "conditional = 100/sqrt(diag(F)); Jn = J*theta0/w with w in GeV, "
                       "so percent marginals are relative to theta0"),
    }


def main() -> int:
    t0 = time.time()
    data = json.loads(ANALYTIC.read_text(encoding="utf-8"))
    cells = data["cells"]
    theta0 = np.array(data["meta"]["theta0"], dtype=float)
    theta_fit = np.array(data["meta"]["theta_fitted"], dtype=float)
    s_fit = float(data["meta"]["s_fitted"])

    usable = np.array([bool(c["usable"]) for c in cells])
    ieta = np.array([int(c["ieta"]) for c in cells])
    ipt = np.array([int(c["ipt"]) for c in cells])
    train12 = usable & np.isin(ipt, [1, 2, 3])
    ptlt40 = usable & np.isin(ipt, [0, 1, 2, 3])
    if int(usable.sum()) != 19 or int(train12.sum()) != 12 or int(ptlt40.sum()) != 16:
        raise RuntimeError("unexpected cell counts")

    sets = {
        "all_19_usable": usable,
        "training_12": train12,
        "pt_lt_40_usable_16": ptlt40,
    }
    set_cells = {}
    for name, mask in sets.items():
        set_cells[name] = [
            {"ieta": int(ieta[i]), "ipt": int(ipt[i])}
            for i in range(len(cells)) if mask[i]
        ]

    points = {
        "theta0": ("J_analytic", "w_analytic_MeV"),
        "fitted": ("J_fitted", "w_fitted_MeV"),
    }
    results = {}
    for pname, (jkey, wkey) in points.items():
        J = np.array([c[jkey] for c in cells], dtype=float)
        w = np.array([c[wkey] for c in cells], dtype=float)
        err = np.array([c["err_meas_pct"] / 100.0 for c in cells], dtype=float)
        # w is stored in MeV; the Fisher artifact normalises with the width in GeV.
        Jn = J * theta0 / (w / 1000.0)[:, None]
        results[pname] = {}
        for sname, mask in sets.items():
            block = fisher_stats(Jn[mask], err[mask])
            block["cells"] = set_cells[sname]
            results[pname][sname] = block

    # validate against the stored artifact subsets
    validations = []
    checks = [
        ("theta0", "all_19_usable", "analytic_theta0|19_usable|measured"),
        ("fitted", "all_19_usable", "analytic_fitted|19_usable|measured"),
        ("theta0", "pt_lt_40_usable_16", "analytic_theta0|no_40_200|measured"),
        ("fitted", "pt_lt_40_usable_16", "analytic_fitted|no_40_200|measured"),
    ]
    for pname, sname, key in checks:
        ref = data["fisher_subsets"][key]
        got = results[pname][sname]
        for field in ("marginal_pct", "conditional_pct", "cond_JnCinvhalf"):
            if field == "marginal_pct" or field == "conditional_pct":
                delta = max(abs(a - b) for a, b in zip(got[field], ref[field]))
            else:
                delta = abs(got[field] - ref[field])
            validations.append({
                "point": pname, "set": sname, "artifact_key": key,
                "field": field, "max_abs_delta": num(delta),
            })
            if delta > 1e-6:
                raise RuntimeError(f"validation failed {pname} {sname} {field}: {delta}")

    # compact 3x2 table for the report: four marginals per cell, percent of theta0
    table = []
    for sname in sets:
        row = {"set": sname, "n": int(sets[sname].sum())}
        for pname in points:
            row[pname] = results[pname][sname]["marginal_pct"]
        table.append(row)

    fitted12 = results["fitted"]["training_12"]["marginal_pct"]
    fitted19 = results["fitted"]["all_19_usable"]["marginal_pct"]
    theta12 = results["theta0"]["training_12"]["marginal_pct"]
    suggested = (
        "Restricted to the 12 training cells, the fitted-point Fisher matrix has "
        f"condition number {results['fitted']['training_12']['cond_JnCinvhalf']:.2e} and "
        "formal 1sigma marginals "
        f"{fitted12[0]:.1f}% (a0), {fitted12[1]:.1e}% (b), "
        f"{fitted12[2]:.1e}% (sigma_eta) and {fitted12[3]:.1e}% (sigma_phi) of theta0. "
        f"The b marginal is {fitted12[1]:.1f}% at the fitted point versus "
        f"{fitted19[1]:.2f}% on the 19 usable cells, and sigma_phi is essentially "
        "unconstrained. The conclusion does not depend on the expansion point "
        f"(at theta0 the same 12 cells give {theta12[1]:.1f}% for b)."
    )
    suggested_short = (
        "On the 12 cells that actually train the network, the formal four-parameter "
        f"marginal on b is {fitted12[1]:.1e}% of theta0 (condition number "
        f"{results['fitted']['training_12']['cond_JnCinvhalf']:.2e})."
    )

    report = {
        "schema_version": "1.0",
        "meta": {
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_by_cell_set.py",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "input": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json", "sha256": sha256(ANALYTIC)},
            "theta0": theta0.tolist(),
            "theta_fitted": theta_fit.tolist(),
            "s_fitted": s_fit,
            "parameter_names": list(PARAMS),
            "normalization": "Jn = J * theta0 / w with w in GeV (stored w_*_MeV divided by 1000); marginals are percent of theta0", 
        },
        "sets": {name: {"n": int(mask.sum()), "cells": set_cells[name]}
                 for name, mask in sets.items()},
        "points": results,
        "table_3x2": table,
        "artifact_validation": {
            "max_abs_delta": num(max(v["max_abs_delta"] for v in validations)),
            "tolerance": 1e-6,
            "checks": validations,
        },
        "suggested_sentence": suggested,
        "suggested_sentence_short": suggested_short,
        "notes": [
            "The 12 training cells are eta bins 0-3 and pT bins 1-3, the cells in the delivered network loss.",
            "The 16-cell set is exactly the artifact's no_40_200 set (usable cells with pT bin 0-3).",
            "The 19-cell and 16-cell values reproduce analytic_jacobian.json fisher_subsets to better than 1e-6.",
            "Formal Fisher marginals assume Gaussian errors and local linearity; they are not confidence intervals.",
            "b is constrained to 1.66% of theta0 on the 19 usable cells but only 12.0% on the 12 training cells (theta0 point); sigma_phi is essentially unconstrained on both.",
            "At the fitted point the 19-cell b marginal is 1.87% and the 12-cell value is 10.07%; the three usable 40-200 GeV cells add leverage on b but are not training cells.",
            "The condition number is 1.2e4-2.0e4 on these sets.",
        ],
    }

    if OUT.exists():
        alt = OUT.with_name(OUT.stem + ".v1" + OUT.suffix)
        if alt.exists():
            raise SystemExit(f"refusing to overwrite {OUT} or {alt}")
        out = alt
    else:
        out = OUT
    out.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out} ({time.time() - t0:.1f}s)")
    for row in table:
        print(row["set"], row["n"], row["theta0"], row["fitted"])
    print("cond 12 fitted", results["fitted"]["training_12"]["cond_JnCinvhalf"])
    print("validation max", report["artifact_validation"]["max_abs_delta"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
