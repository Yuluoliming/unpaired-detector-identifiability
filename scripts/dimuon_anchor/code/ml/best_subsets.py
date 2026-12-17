"""A2: exact best anchor subsets for m = 4, 6, 8.

Metric, matching Fig. 3 and results/ml/selection_recheck.json:
    A_c = J_c / (err_c * w_c),  F = sum_c A_c A_c^T,
    target = 1/sqrt(lambda_min(F)).
J_c is the four-vector d sigma_m / d theta at theta0, w_c the model width.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.analytic_jacobian import M0, THETA0, err_measured, load_cells

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "best_subsets.json"
FLOOR = 4.089211337465398e-4
BEST4 = 4.6232987436932904e-4


def subset_value(idx, A):
    ii = np.asarray(idx, dtype=int)
    F = A[ii].T @ A[ii]
    ev = np.linalg.eigvalsh(F)
    if ev[0] <= 0:
        return float("inf")
    return float(1.0 / np.sqrt(ev[0]))


def main() -> int:
    cells = load_cells()
    err_all = err_measured(cells)
    keep = [i for i, e in enumerate(err_all) if e < 1e8]
    if len(keep) != 19:
        raise SystemExit(f"expected 19 usable cells, got {len(keep)}")
    cs = [cells[i] for i in keep]
    jf = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json")
                    .read_text(encoding="utf-8"))
    by = {(c["ieta"], c["ipt"]): c for c in jf["cells"]}
    J = np.array([by[(c["ie"], c["ip"])]["J_analytic"] for c in cs], dtype=float)
    w = np.array([by[(c["ie"], c["ip"])]["w_analytic_MeV"] for c in cs], dtype=float) / 1000.0
    err = np.array([by[(c["ie"], c["ip"])]["err_meas_pct"] for c in cs], dtype=float) / 100.0
    A = J / (err * w)[:, None]

    all_idx = np.arange(19)
    floor = subset_value(all_idx, A)
    if abs(floor / FLOOR - 1.0) > 1e-6:
        raise SystemExit(f"floor mismatch: {floor:.12e} vs {FLOOR:.12e}")

    result = {
        "task": "A2 best subsets",
        "metric": "1/sqrt(lambda_min(F)), F=sum_c J_c J_c^T/(err_c w_c)^2; w in GeV",
        "n_usable": 19,
        "floor": floor,
        "floor_expected": FLOOR,
        "floor_relative_error": float(floor / FLOOR - 1.0),
        "m": {},
        "question_a_best4_has_highpt": None,
        "question_b": ("The weakest direction is sigma_phi-dominated; the b term is "
                       "fixed by high-pT lever arm. A subset optimized for the "
                       "weakest direction need not maximize the high-pT lever arm, "
                       "so the two optima can differ."),
    }

    for m in (4, 6, 8):
        combos = list(itertools.combinations(range(19), m))
        vals = []
        for idx in combos:
            vals.append((subset_value(idx, A), idx))
        vals.sort(key=lambda t: t[0])
        top = []
        for val, idx in vals[:3]:
            members = []
            for j in idx:
                c = cs[j]
                members.append({
                    "usable_index": int(j),
                    "ieta": int(c["ie"]), "ipt": int(c["ip"]),
                    "abseta": [float(x) for x in c["abseta"]],
                    "apt": [float(x) for x in c["apt"]],
                })
            top.append({
                "cells": members,
                "value": float(val),
                "value_over_floor": float(val / floor),
                "n_highpt": int(sum(1 for c in members if c["ipt"] == 4)),
            })
        result["m"][str(m)] = {
            "n_subsets": len(combos),
            "top3": top,
        }
        if m == 4:
            result["question_a_best4_has_highpt"] = top[0]["n_highpt"] > 0
            if abs(top[0]["value"] / BEST4 - 1.0) > 1e-6:
                raise SystemExit(f"best4 mismatch: {top[0]['value']:.12e} vs {BEST4:.12e}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "floor": floor,
        "best4": result["m"]["4"]["top3"][0]["value"],
        "best4_cells": result["m"]["4"]["top3"][0]["cells"],
        "best4_has_highpt": result["question_a_best4_has_highpt"],
        "m6_best": result["m"]["6"]["top3"][0]["value"],
        "m8_best": result["m"]["8"]["top3"][0]["value"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
