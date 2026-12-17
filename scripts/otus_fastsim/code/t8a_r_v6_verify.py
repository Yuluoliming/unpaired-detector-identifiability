# -*- coding: utf-8 -*-
"""T8a-r V6: aggregate the per-region manifests into verify/T8a-r/V6_embed.json.

Reads work/truth/embed_v1/manifest_<region>.json (written by
code/t8a_r_v6_build.py) and re-checks the stored npz samples, then writes the
V6 verify artefact with, per resonance and cell: the peak-window pair count, the
sideband pair count, sum(w) and N_eff, plus the blocked-cell / blocked-resonance
state.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

IN_ROOT = os.path.join(r"D:\otus_program_data\otus_fastsim\truth", "embed_v1")
OUT_JSON = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r", "V6_embed.json")
REGIONS = ("jpsi", "psi2s", "ups1s", "z")
TOL = 1e-9


def _rel(path):
    # M4 fix 7 (2026-12-08): relative to the workspace when inside it, else the absolute path (the embed files are
    # on D:); it was relative to the old project root, which M4 split by type
    p = os.path.normpath(os.path.abspath(path))
    try:
        r = os.path.relpath(p, r"C:\Users\AhrixMarin\Desktop\otus_program")
    except ValueError:
        return p.replace(os.sep, "/")
    return (p if r.startswith("..") else r).replace(os.sep, "/")


def check_cell_file(path, entry):
    """Re-read one stored npz and check it against its manifest entry."""
    info = {"file": _rel(path), "exists": os.path.exists(path)}
    if not info["exists"]:
        info["ok"] = False
        info["error"] = "missing file"
        return info
    with np.load(path) as d:
        cell = np.asarray(d["cell"])
        w = np.asarray(d["weight"], dtype=np.float64)
        n = int(cell.size)
        info["n_pairs"] = n
        info["cell"] = int(cell[0]) if n else None
        info["n_peak_weight1"] = int(np.count_nonzero(w == 1.0))
        info["sum_w"] = float(w.sum())
        info["sum_w2"] = float(np.square(w).sum())
    ok = True
    if n != int(entry["n_pairs_stored"]):
        ok = False
        info["error_n"] = [n, int(entry["n_pairs_stored"])]
    if info["cell"] is not None and info["cell"] != int(entry["cell_index"]):
        ok = False
        info["error_cell"] = [info["cell"], int(entry["cell_index"])]
    if info["n_peak_weight1"] != int(entry["peak_kept"]):
        ok = False
        info["error_peak"] = [info["n_peak_weight1"], int(entry["peak_kept"])]
    if abs(info["sum_w"] - float(entry["sum_w"])) > TOL * max(1.0, abs(float(entry["sum_w"]))):
        ok = False
        info["error_sum_w"] = [info["sum_w"], float(entry["sum_w"])]
    info["ok"] = ok
    return info


def summarise_region(region):
    path = os.path.join(IN_ROOT, "manifest_%s.json" % region)
    if not os.path.exists(path):
        return {"status": "missing", "reason": "manifest not found: " + _rel(path)}
    with open(path, encoding="utf-8") as fh:
        man = json.load(fh)
    if man.get("status") != "ok":
        return {
            "status": man.get("status", "unknown"),
            "reason": man.get("reason"),
            "blocked_cells": man.get("blocked_cells", {}),
            "sigma_source": man.get("sigma_source"),
            "manifest": _rel(path),
        }

    cells = {}
    checks = []
    n_eff_min = None
    peak_min = None
    peak_max = 0
    kept_max = 0
    sb_tot = 0
    by_variant = {v: {"min_peak_pairs": None, "max_peak_pairs": 0,
                      "min_peak_pairs_kept": None, "max_peak_pairs_kept": 0,
                      "n_eff_min": None, "sideband_pairs_total": 0,
                      "sum_w_total": 0.0, "n_pairs_outside_windows_total": 0}
                  for v in man["variants"]}
    for lab, entry in man["cells"].items():
        c_out = {"cell_index": int(entry["cell_index"]),
                 "sigma_gev": entry.get("sigma_gev"),
                 "n_pairs_in_cell": entry.get("n_pairs_in_cell")}
        for v in man["variants"]:
            e = entry[v]
            c_out[v] = {
                "peak_pairs": int(e["peak_total"]),
                "peak_pairs_kept": int(e["peak_kept"]),
                "sideband_pairs": int(e["sideband_total"]),
                "peak_scale": float(e["peak_scale"]),
                "sideband_weight_w": float(man["variant_windows"][v]["sideband_weight_w"]),
                "sideband_weight_applied": float(e["sideband_weight_applied"]),
                "sum_w": float(e["sum_w"]),
                "sum_w2": float(e["sum_w2"]),
                "n_eff": float(e["n_eff"]),
                "n_pairs_stored": int(e["n_pairs_stored"]),
                "n_pairs_outside_windows": e.get("n_pairs_outside_windows"),
                "window_gev": e["window_gev"],
                "rebuild_mass_dev_gev": float(e["rebuild_mass_dev_gev"]),
                "file": e["file"],
            }
            peak_min = e["peak_total"] if peak_min is None else min(peak_min, int(e["peak_total"]))
            peak_max = max(peak_max, int(e["peak_total"]))
            kept_max = max(kept_max, int(e["peak_kept"]))
            sb_tot += int(e["sideband_total"])
            ne = float(e["n_eff"])
            n_eff_min = ne if n_eff_min is None else min(n_eff_min, ne)
            bv = by_variant[v]
            pt = int(e["peak_total"])
            pk = int(e["peak_kept"])
            bv["min_peak_pairs"] = pt if bv["min_peak_pairs"] is None else min(bv["min_peak_pairs"], pt)
            bv["max_peak_pairs"] = max(bv["max_peak_pairs"], pt)
            bv["min_peak_pairs_kept"] = pk if bv["min_peak_pairs_kept"] is None else min(bv["min_peak_pairs_kept"], pk)
            bv["max_peak_pairs_kept"] = max(bv["max_peak_pairs_kept"], pk)
            bv["n_eff_min"] = ne if bv["n_eff_min"] is None else min(bv["n_eff_min"], ne)
            bv["sideband_pairs_total"] += int(e["sideband_total"])
            bv["sum_w_total"] += float(e["sum_w"])
            bv["n_pairs_outside_windows_total"] += int(e.get("n_pairs_outside_windows") or 0)
            chk = check_cell_file(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program", e["file"]),
                                  dict(e, cell_index=entry["cell_index"]))
            chk["cell"] = lab
            chk["variant"] = v
            checks.append(chk)
        cells[lab] = c_out

    totals = {}
    for v in man["variants"]:
        t = man["totals"][v]
        totals[v] = {
            "peak_pairs": int(t["peak_total"]),
            "peak_pairs_kept": int(t["peak_kept"]),
            "sideband_pairs": int(t["sideband_total"]),
            "sideband_weight_w": float(t["sideband_weight_w"]),
            "sideband_weight_applied": float(t["sideband_weight_applied"]),
            "sum_w": float(t["sum_w"]),
            "sum_w2": float(t["sum_w2"]),
            "n_eff": float(t["n_eff"]),
            "n_pairs_in_usable_cells": t.get("n_pairs_in_usable_cells"),
            "n_pairs_outside_windows": t.get("n_pairs_outside_windows"),
        }

    # arithmetic self-consistency of the per-cell counters
    consist = {"per_variant": {}, "sideband_weight_ok": True, "n_eff_ok": True,
               "worst_weight_absdiff": 0.0, "worst_n_eff_absdiff": 0.0}
    for v in man["variants"]:
        pc = sum(int(c[v]["peak_pairs"]) for c in cells.values())
        pb = sum(int(c[v]["sideband_pairs"]) for c in cells.values())
        ow = sum(int(c[v].get("n_pairs_outside_windows") or 0) for c in cells.values())
        usable = int(man.get("n_pairs_in_usable_cells", 0))
        consist["per_variant"][v] = {
            "peak_plus_sideband_plus_outside": pc + pb + ow,
            "n_pairs_in_usable_cells": usable,
            "ok": (pc + pb + ow) == usable,
        }
    for lab, c in cells.items():
        for v in man["variants"]:
            e = c[v]
            expect = float(e["peak_pairs_kept"]) + float(e["sideband_weight_applied"]) * float(e["sideband_pairs"])
            d = abs(expect - float(e["sum_w"]))
            consist["worst_weight_absdiff"] = max(consist["worst_weight_absdiff"], d)
            if d > 1e-6 * max(1.0, abs(expect)):
                consist["sideband_weight_ok"] = False
            ne = float(e["sum_w"]) ** 2 / float(e["sum_w2"]) if e["sum_w2"] else 0.0
            dn = abs(ne - float(e["n_eff"]))
            consist["worst_n_eff_absdiff"] = max(consist["worst_n_eff_absdiff"], dn)
            if dn > 1e-9 * max(1.0, abs(ne)):
                consist["n_eff_ok"] = False
    consist["blocked_pairs_sum"] = int(sum(int(x.get("n_pairs_in_cell", 0) or 0)
                                           for x in man.get("blocked_cells", {}).values()))
    consist["n_pairs_dropped_in_skipped_cells"] = int(man["n_pairs_dropped_in_skipped_cells"])
    consist["blocked_pairs_sum_ok"] = (consist["blocked_pairs_sum"]
                                       == consist["n_pairs_dropped_in_skipped_cells"])
    consist["all_ok"] = (all(x["ok"] for x in consist["per_variant"].values())
                         and consist["sideband_weight_ok"] and consist["n_eff_ok"]
                         and consist["blocked_pairs_sum_ok"])

    all_ok = all(c["ok"] for c in checks)
    out = {
        "status": "ok" if all_ok else "check_failed",
        "sigma_source": man.get("sigma_source"),
        "variant_windows": man["variant_windows"],
        "max_peak_pairs": int(man["max_peak_pairs"]),
        "cells_usable": int(man["cells_usable"]),
        "cells_total": int(man["cells_total"]),
        "blocked_cells": man.get("blocked_cells", {}),
        "blocked_cell_reason_codes": sorted({str(v.get("reason_code")) for v in
                                             man.get("blocked_cells", {}).values()
                                             if isinstance(v, dict)}),
        "skipped_cell_pair_counts": man.get("skipped_cell_pair_counts", {}),
        "n_pairs_in_usable_cells": int(man.get("n_pairs_in_usable_cells", 0)),
        "n_pairs_dropped_in_skipped_cells": int(man["n_pairs_dropped_in_skipped_cells"]),
        "n_pairs_scanned": int(man["n_pairs_scanned"]),
        "n_pairs_valid_grid": int(man["n_pairs_valid_grid"]),
        "n_pairs_out_of_grid": int(man["n_pairs_out_of_grid"]),
        "n_pairs_in_region_cells": int(man["n_pairs_in_region_cells"]),
        "seed_base": int(man["seed_base"]),
        "z_mass_sampling": man.get("z_mass_sampling"),
        "cells": cells,
        "totals": totals,
        "check": {
            "n_files_checked": len(checks),
            "all_files_ok": all_ok,
            "failed": [c for c in checks if not c["ok"]],
        },
        "min_peak_pairs_per_cell": peak_min,
        "max_peak_pairs_per_cell": peak_max,
        "max_peak_pairs_kept_per_cell": kept_max,
        "n_eff_min": n_eff_min,
        "sideband_pairs_total": sb_tot,
        "by_variant": by_variant,
        "consistency": consist,
        "wall_s": float(man.get("wall_s", 0.0)),
        "manifest": _rel(path),
        "storage_root": man["storage"]["root"],
        "cells_usable_labels": sorted(cells),
    }
    return out


def main():
    out = {
        "task": "T8a-r V6 (U5 embedded truth, new source identifier)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "task_book": [
            "task_book/OTUS_FASTSIM_T8a-r_RERUN_FOR_DEEPSEEK_2026-11-07.md (V6)",
            "task_book/OTUS_FASTSIM_T8a_P3_EMBEDDED_TRUTH_AND_ANCHOR_FITS_FOR_DEEPSEEK_2026-11-07.md (U5)",
        ],
        "method": {
            "source_id": "(shard int16, row int32, event_id int64), 14 little-endian bytes",
            "peak_subsample": "ascending sha256 of the source identifier, keep the first "
                              "max_peak_pairs per cell and resonance",
            "sideband_weight": "w = -peak_width/sideband_width, scaled by kept/peak_total",
            "rebuild": "truth.rebuild.rebuild_at_mass_4vec at the PDG mass; for the Z the "
                       "mass is drawn from work/priors/fsr_v2/z_fsr_v2.npz (inverse CDF, "
                       "seed = seed_base + stored-pair ordinal)",
            "fsr": "no FSR kernel applied in V6 (V8 applies it)",
            "grid": "D48 (R13): per-muon pt > 3.5 GeV and |eta| < 2.4; out-of-grid pairs dropped",
            "max_peak_pairs": 1000000,
        },
        "regions": {},
    }
    for region in REGIONS:
        out["regions"][region] = summarise_region(region)
        r = out["regions"][region]
        print("%-6s status=%-12s usable=%s/%s  min_peak=%s  n_eff_min=%s  wall=%.1fs"
              % (region, r.get("status"), r.get("cells_usable"), r.get("cells_total"),
                 r.get("min_peak_pairs_per_cell"), r.get("n_eff_min"), r.get("wall_s", 0.0)))
    out["wall_s_total"] = float(sum(r.get("wall_s", 0.0) for r in out["regions"].values()))
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print("->", _rel(OUT_JSON))
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
