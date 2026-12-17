# -*- coding: utf-8 -*-
"""U4 step 1b: compare the reproduced legacy anchor table with the upstream
results stored in dimuon_anchor/results/anchoring/summary.json.

The upstream summary keeps only a subset of cells (jpsi 20, psi2s 18,
ups1s 16, z 10 -- z cells were hand-picked), and its values are in GeV.
Writes verify/T8a/U4_old_compare.json.
"""
from __future__ import annotations

import json
from pathlib import Path

REPRO = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_old_repro.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_old_compare.json"
REGIONS = ("jpsi", "psi2s", "ups1s", "z")
GEV_FIELDS = ("mu", "sigma", "gamma")


def main() -> dict:
    d = json.loads(REPRO.read_text(encoding="utf-8"))
    summary = d["upstream_comparison"]["summary"]
    repro = d["cells"]
    out = {"source_repro": str(REPRO), "source_upstream_summary": "dimuon_anchor/results/anchoring/summary.json",
           "regions": {}}
    for reg in REGIONS:
        mine = {(c["ieta"], c["ipt"]): c for c in repro[reg]}
        up = summary.get(reg, {})
        rows = []
        for key, sl in up.items():
            ie, ip = (int(v) for v in key.split("-"))
            c = mine.get((ie, ip))
            if c is None or not c.get("converged"):
                rows.append({"cell": key, "matched_fit": False,
                             "upstream_mu_GeV": sl["mu"],
                             "upstream_sigma_GeV": sl["sigma"],
                             "upstream_n_window": sl["n_window"]})
                continue
            rows.append({
                "cell": key,
                "matched_fit": True,
                "d_mu_MeV": (c["mu"] - sl["mu"]) * 1e3,
                "d_sigma_MeV": (c["sigma"] - sl["sigma"]) * 1e3,
                "d_n_window": c["n_window"] - sl["n_window"],
                "upstream_usable": sl.get("usable"),
                "repro_usable": c.get("usable"),
            })
        matched = [r for r in rows if r["matched_fit"]]
        out["regions"][reg] = {
            "n_cells_repro": len(mine),
            "n_cells_upstream": len(up),
            "n_matched": len(matched),
            "max_abs_d_mu_MeV": max((abs(r["d_mu_MeV"]) for r in matched), default=None),
            "max_abs_d_sigma_MeV": max((abs(r["d_sigma_MeV"]) for r in matched), default=None),
            "max_abs_d_n_window": max((abs(r["d_n_window"]) for r in matched), default=None),
            "n_usable_mismatch": sum(1 for r in matched if bool(r["upstream_usable"]) != bool(r["repro_usable"])),
            "rows": rows,
        }

    # legacy problem tags, aggregated per region (cells without a fit carry a
    # 'reason' instead of 'tags')
    tags = {}
    for reg in REGIONS:
        items = d["legacy_problem_list"].get(reg, [])
        counts = {"n_cells_total": len(items), "n_cells_fitted": 0,
                  "n_cells_not_fitted": 0}
        for it in items:
            if "tags" in it:
                counts["n_cells_fitted"] += 1
                for t in it["tags"]:
                    counts[t] = counts.get(t, 0) + 1
            else:
                counts["n_cells_not_fitted"] += 1
        tags[reg] = counts
    out["legacy_problem_tags"] = tags

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, sort_keys=False), encoding="utf-8")
    for reg, r in out["regions"].items():
        print("%-6s repro %2d upstream %2d matched %2d | d_mu %s d_sigma %s d_n %s | usable mism %d"
              % (reg, r["n_cells_repro"], r["n_cells_upstream"], r["n_matched"],
                 ("%.3g" % r["max_abs_d_mu_MeV"]) if r["max_abs_d_mu_MeV"] is not None else "-",
                 ("%.3g" % r["max_abs_d_sigma_MeV"]) if r["max_abs_d_sigma_MeV"] is not None else "-",
                 ("%.3g" % r["max_abs_d_n_window"]) if r["max_abs_d_n_window"] is not None else "-",
                 r["n_usable_mismatch"]))
    print("written", OUT)
    return out


if __name__ == "__main__":
    main()