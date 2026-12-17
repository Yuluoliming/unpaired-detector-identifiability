"""T3 V8: aggregate the already-written V2/V3 numbers needed by the report.

Reads only verify/V2_origin_proxies.json and verify/V3_charge_phi.json; writes
verify/V8_numbers.json. No ROOT access, no recomputation of physics.
"""
import json
import os

import numpy as np

VERIFY = "verify"
OUT = os.path.join(VERIFY, "V8_numbers.json")


def load(name):
    with open(os.path.join(VERIFY, name), encoding="utf-8") as fh:
        return json.load(fh)


def main():
    v2 = load("V2_origin_proxies.json")
    v3 = load("V3_charge_phi.json")

    cells = v2["cells"]
    grid = [c for c in cells if isinstance(c["cell"], int) and c["cell"] < 20]
    out = {"source": {"V2": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/V2_origin_proxies.json",
                      "V3": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/V3_charge_phi.json"},
           "V2": {}, "V3": {}}

    # ---- V2: per-cell ratios, grid only -------------------------------------
    # summary table holds B_over_A / C_over_A; use it for the ratios
    st = [r for r in v2["summary_table"]
          if isinstance(r["cell"], int) and r["cell"] < 20]
    ba = [r["B_over_A"]["sigma68_ratio"] for r in st if r["B_over_A"]["valid"]]
    ca = [r["C_over_A"]["sigma68_ratio"] for r in st if r["C_over_A"]["valid"]]
    ba_f3 = [r["B_over_A"]["f3_diff"] for r in st if r["B_over_A"]["valid"]]
    ca_f3 = [r["C_over_A"]["f3_diff"] for r in st if r["C_over_A"]["valid"]]
    ba_med = [r["B_over_A"]["med_diff"] for r in st if r["B_over_A"]["valid"]]
    ca_med = [r["C_over_A"]["med_diff"] for r in st if r["C_over_A"]["valid"]]
    ba_med_a = [r["B_over_A"]["med_A"] for r in st if r["B_over_A"]["valid"]]
    ca_med_a = [r["C_over_A"]["med_A"] for r in st if r["C_over_A"]["valid"]]

    fmt = lambda x: {"min": float(np.min(x)), "max": float(np.max(x)),
                     "n": len(x)}
    out["V2"]["grid_cells"] = len(st)
    out["V2"]["B_over_A_sigma68_ratio"] = fmt(ba)
    out["V2"]["C_over_A_sigma68_ratio"] = fmt(ca)
    out["V2"]["B_over_A_f3_diff"] = fmt(ba_f3)
    out["V2"]["C_over_A_f3_diff"] = fmt(ca_f3)
    out["V2"]["B_over_A_med_diff"] = fmt(ba_med)
    out["V2"]["C_over_A_med_diff"] = fmt(ca_med)
    out["V2"]["A_med"] = fmt(ba_med_a)
    out["V2"]["n_A_range"] = fmt([r["n_A"] for r in st])

    # ID / isolation pass rates per group, muon-weighted over ALL |13| cells
    idacc = {g: {"soft_num": 0.0, "soft_den": 0, "tight_num": 0.0,
                 "tight_den": 0} for g in ("A", "B", "C", "none")}
    for c in cells:
        for g, blk in c.get("groups", {}).items():
            n = blk.get("N", 0)
            if "softId_rate" in blk:
                idacc[g]["soft_num"] += blk["softId_rate"] * n
                idacc[g]["soft_den"] += n
            if "tightId_rate" in blk:
                idacc[g]["tight_num"] += blk["tightId_rate"] * n
                idacc[g]["tight_den"] += n
    out["V2"]["id_pass_rates"] = {
        g: {"softId": (d["soft_num"] / d["soft_den"]) if d["soft_den"] else None,
            "tightId": (d["tight_num"] / d["tight_den"]) if d["tight_den"] else None,
            "N_soft": d["soft_den"], "N_tight": d["tight_den"]}
        for g, d in idacc.items()}

    # ---- V3: charge split and phi structure --------------------------------
    se = v3["signed_eta"]["rows"]
    diffs = [r["med_diff_plus_minus"] for r in se]
    out["V3"]["n_plus_minus"] = {"plus": v3["counts"]["n_plus"],
                                 "minus": v3["counts"]["n_minus"],
                                 "abs13": v3["counts"]["n_muons_abs13"]}
    out["V3"]["signed_eta_med_diff"] = {
        "rows": [{"eta_range": r["eta_range"],
                  "med_plus": r["plus"]["med"], "med_minus": r["minus"]["med"],
                  "diff": r["med_diff_plus_minus"],
                  "diff_err_paired": r.get("med_diff_err_paired")} for r in se],
        "min": float(np.min(diffs)), "max": float(np.max(diffs)),
    }

    phi_rows = v3["phi_structure"]["rows"]
    amps = []
    for r in phi_rows:
        meds = list(r["plus"]["med"]) + list(r["minus"]["med"])
        if meds:
            amps.append({"eta_bin": r["eta_bin"], "pt_column": r["pt_column"],
                         "amp": float(max(meds) - min(meds)),
                         "med_min": float(min(meds)), "med_max": float(max(meds))})
    out["V3"]["phi_structure_amp"] = {
        "definition": "max(med)-min(med) over the 12 phi bins x both charges of one (eta,pT) row",
        "rows": amps,
        "max": max(a["amp"] for a in amps) if amps else None,
    }

    out["V3"]["charge_cell_max"] = max(
        ({"cell": c["cell"], "label": c["label"],
          "diff": c["med_diff_plus_minus"],
          "diff_err_paired": c["med_diff_err_paired"],
          "med_plus": c["plus"]["r_k"]["med"],
          "med_minus": c["minus"]["r_k"]["med"]}
         for c in v3["cells"] if isinstance(c["cell"], int)),
        key=lambda x: abs(x["diff"]))

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", OUT)
    print(json.dumps({k: out["V2"][k] for k in
                      ("B_over_A_sigma68_ratio", "C_over_A_sigma68_ratio",
                       "id_pass_rates")}, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
