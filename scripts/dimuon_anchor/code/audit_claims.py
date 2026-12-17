"""Audit: pull every claimed number out of the artifacts, in one place.

Why this exists
    Three of the last four defects in this project were text that had drifted
    from its artifact: a hardcoded pass rate, a docstring that named the wrong
    background model, and a validation JSON that belonged to a different
    checkpoint. This script makes the drift visible instead of trusting memory.

Run:  python code/audit_claims.py [--json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")


def load(rel):
    p = ROOT / rel
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    out = {}

    hv = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json")
    if hv:
        out["closure"] = {
            "checkpoint": hv.get("checkpoint"),
            "tolerance": hv.get("tolerance"),
            "overall": hv.get("overall_primary"),
            "per_region": {r: {"n_bins": v.get("n_bins"),
                               "n_pass": v.get("n_pass"),
                               "median_ratio": v.get("median_ratio")}
                           for r, v in (hv.get("regions") or {}).items()},
        }

    pp = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position_v7.json")
    if pp:
        out["peak_position"] = pp

    ct = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/cycle_test.json")
    if ct:
        out["cycle"] = {k: v for k, v in ct.items()
                        if isinstance(v, (int, float, str, dict))}

    enc = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/encoder_kinfit.json")
    if enc:
        out["encoder"] = enc

    eff = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/efficiency.json")
    if eff:
        out["efficiency"] = {r: {"ks_y": v.get("ks_y_test"),
                                 "ks_abseta": v.get("ks_abseta_test"),
                                 "ks_pt": v.get("ks_pt_fitted")}
                             for r, v in eff.items()}

    bud = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json")
    if bud:
        rows = bud.get("rows") or bud.get("entries") or []
        out["budget"] = {"n_total": len(rows),
                         "n_measured": sum(1 for r in rows
                                           if "measured" in str(r.get("kind", "")).lower()
                                           and "not measured" not in str(r.get("kind", "")).lower())}

    zb = load("D:/otus_program_data/dimuon_anchor/zpriors/zprior_build_report.json")
    if zb:
        out["prior"] = {"total_pairs": zb.get("total_pairs"),
                        "per_source": {k: v.get("n") for k, v
                                       in (zb.get("sources") or {}).items()},
                        "cut_by_mass_window": zb.get("cut_by_mass_window"),
                        "validation": {k: {"median_m": v.get("median_m"),
                                           "rel_dev": v.get("rel_dev"),
                                           "accepted": v.get("accepted")}
                                       for k, v in (zb.get("validation") or {}).items()}}

    pm = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_kinematic_mismatch.json")
    if pm:
        out["prior_kinematic_ratio"] = {r: round(v["ratio"], 2)
                                        for r, v in pm.items()}

    ib = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/info_budget.json")
    if ib:
        out["info_budget_keys"] = sorted(ib.keys())[:12]

    print(json.dumps(out, indent=1, default=str))
    if "--json" not in sys.argv:
        print("\nNow grep the paper for each of these; any number that differs is a"
              " stale claim.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
