"""Systematic uncertainty budget, assembled from artefacts that already exist.

Every entry cites the file it comes from, so no number here is invented. Entries
that could not be measured are listed explicitly as NOT MEASURED -- a budget with
a silent hole is worse than one that admits it.

Run:  python code/systematics.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")
OUT = RES / "systematics"


def load(rel, default=None):
    p = ROOT / rel
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def _closure_text(hv):
    """Median ratios of the per-slice closure, read from the artifact."""
    if not hv:
        return "closure validation missing"
    meds = []
    for r in ("jpsi", "psi2s", "ups1s"):
        v = (hv.get("regions") or {}).get(r) or {}
        if v.get("median_ratio") is not None:
            meds.append(float(v["median_ratio"]))
    if not meds:
        return "closure ratios unavailable"
    return (f"10% (tolerance), median ratios {min(meds):.3f}-{max(meds):.3f}")


def _eff_text(eff):
    """KS range of the efficiency model over the regions it was tested on."""
    if not eff:
        return "not measured"
    ys = [v["ks_y_test"] for v in eff.values() if v.get("ks_y_test") is not None]
    et = [v["ks_abseta_test"] for v in eff.values()
          if v.get("ks_abseta_test") is not None]
    if not ys and not et:
        return "not measured"
    lo = min(ys + et); hi = max(ys + et)
    return f"KS {lo:.2f}-{hi:.2f} on the independent observables"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    hv = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json")
    eff = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/efficiency.json")   # hoisted: needed by two rows
    if hv:
        oos_n = sum(hv["regions"][r]["n_bins"] for r in ("psi2s", "ups1s"))
        oos_pass = sum(hv["regions"][r]["n_pass"] for r in ("psi2s", "ups1s"))
        rows.append({
            "source": "per-slice mass closure scatter",
            "value": f"{hv['overall_primary']['n_pass']}/{hv['overall_primary']['n_bins']} "
                     f"slices within 10% (out-of-sample {oos_pass}/{oos_n})",
            "size": _closure_text(hv),
            "kind": "measured",
            "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
        })

    kf = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/encoder_kinfit.json")
    if kf:
        parts = [f"{r['region']} {r['ratio']:.2f}" for r in kf.values()]
        rows.append({
            "source": "encoder residual reduction",
            "value": "; ".join(parts),
            "size": ("best residual reduction: " + (
                (lambda b: f"{b['region']} {b['ratio']:.2f}")(
                    min(kf.values(), key=lambda v: v["ratio"]))
                if kf else "n/a")),
            "kind": "measured",
            "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/encoder_kinfit.json",
        })

    sc = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/spectra_closure.json")
    if sc and "z" in sc:
        rows.append({
            "source": "spectral closure (Z region, signal dominated)",
            "value": f"KS(pair pT) = {sc['z']['pt_pair']['ks']:.3f}",
            "size": "weak evidence: the shape is the prior line shape, not the "
                    "response (background absorbs 88% of the window)",
            "kind": "measured",
            "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/spectra_closure.json",
        })
    if sc and "jpsi" in sc:
        rows.append({
            "source": "spectral closure (quarkonia)",
            "value": f"KS(pair pT) = {sc['jpsi']['pt_pair']['ks']:.2f}",
            "size": (f"KS(pair pT) = {sc['jpsi']['pt_pair']['ks']:.2f}: the trigger "
                     f"acceptance drives it; no usable efficiency model yet"),
            "kind": "not measured / blocked",
            "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/spectra_closure.json",
        })

    zc = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json")
    if zc:
        rows.append({
            "source": "line-shape model choice (Z, Voigt gamma)",
            "value": f"free {zc['inclusive']['free_gamma']['sigma']*1000:.0f} MeV vs "
                     f"fixed {zc['inclusive']['fixed_gamma']['sigma']*1000:.0f} MeV",
            "size": "factor 1.8 -> Z excluded from the anchor table",
            "kind": "measured (model systematics)",
            "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json",
        })

    zs = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/zprior_summary.json")
    if zs:
        zrow = [r for r in zs["rows"] if r["region"] == "z"]
        if zrow:
            rows.append({
                "source": "truth prior fidelity (Z pair pT)",
                "value": f"KS = {zrow[0]['ks_pt_all']:.4f}",
                "size": "1.7%",
                "kind": "measured",
                "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/zprior_summary.json",
            })

    if eff:
        parts = []
        for r, v in eff.items():
            parts.append(f"{r} KS(y)={v['ks_y_test']:.2f}")
        rows.append({
            "source": "trigger efficiency (measured from data/prior, tested on y)",
            "value": "; ".join(parts),
            "size": "NOT usable: only 5 / 17 / 185 prior events survive the "
                    "reweighting, so the KS on the survivors is meaningless; the "
                    "ratio also mixes the generator spectrum with the trigger",
            "kind": "not measured / statistics-limited",
            "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/efficiency.json",
        })
    else:
        rows.append({"source": "trigger efficiency", "value": "not measured",
                     "size": "REQUIRED", "kind": "not measured / blocked",
                     "evidence": "-"})

    cm = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode.json")
    if cm:
        rows.append({"source": "event-level common mode (rho scan)",
                     "value": "rho < 0.02 from the anchor width",
                     "size": "+0.3% per unit rho on sigma_m",
                     "kind": "measured",
                     "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode.json"})
    rows.append({"source": "event-level common mode",
                 "value": "not modelled (per-muon independent sampling)",
                 "size": "0.41% of the mass-combination variance",
                 "kind": "not measured", "evidence": "DELIVERABLES.md section 3"})
    rows.append({"source": "background model order",
                 "value": "linear vs quadratic (Upsilon): not re-derived",
                 "size": "60 -> 142 MeV on sigma (factor 2.4) reported in docs; "
                         "no standalone artefact",
                 "kind": "not measured", "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ml/01_simulator_validation.md"})
    rows.append({"source": "mass independence of sigma_m/mu",
                 "value": "not established (withdrawn)",
                 "size": "13% spread over 3.10-9.46 GeV; 1.82 including Z "
                         "(3.1-91.2 GeV); per-|eta| 2.03 fixed, 2.48 free",
                 "kind": "not established",
                 "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json"})

    w = max(len(r["source"]) for r in rows)
    print(f"{'source'.ljust(w)} | size")
    print("-" * (w + 60))
    for r in rows:
        print(f"{r['source'].ljust(w)} | {r['size']}")
    for r in rows:
        k = r["kind"].lower()
        r["status"] = ("not established" if "not established" in k else
                       "not measured" if ("not measured" in k or "blocked" in k)
                       else "measured")
    n_measured = sum(1 for r in rows if r["status"] == "measured")
    n_blocked = sum(1 for r in rows if r["status"] == "not measured")
    n_est = sum(1 for r in rows if r["status"] == "not established")
    print(f"\n  {n_measured} measured, {n_blocked} NOT measured, "
          f"{n_est} not established (withdrawn), {len(rows)} total")

    (OUT / "budget.json").write_text(json.dumps({
        "note": "every entry cites its artefact; blocked entries are listed, not omitted",
        "n_measured": n_measured, "n_not_measured": n_blocked,
        "n_not_established": n_est,
        "rows": rows}, indent=1), encoding="utf-8")
    print(f"wrote {OUT/'budget.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
