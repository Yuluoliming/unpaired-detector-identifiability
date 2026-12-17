import json
import sys

p = sys.argv[1]
with open(p, encoding="utf-8") as fh:
    doc = json.load(fh)
print("status", doc.get("status"), "wall_s", doc.get("wall_s"))
print("selection", json.dumps({k: doc.get("selection", {}).get(k) for k in
      ("usable_cells", "gen_cell_counts_all", "kept_per_cell", "n_world_pairs",
       "cap_applied_cells")}, indent=1))
print("R_copy", json.dumps(doc.get("R_copy", {}), indent=1))
print("identity.rebuild", json.dumps(doc["identity"].get("rebuild", {}), indent=1))
h = doc["identity"].get("histogram", {})
keys = ("entry_sequence_identical", "n_entries_O", "n_entries_Z0",
        "n_differing_entries", "n_differing_bins_20cells",
        "max_edge_distance_of_differing_gev", "n_entries_within_1e_6_of_edge",
        "all_differing_within_1e_6_of_edge", "merged_hist_identical",
        "per_cell_hist_identical", "pass")
print("identity.histogram", json.dumps({k: h.get(k) for k in keys}, indent=1))
print("identity.kernel", json.dumps(doc["identity"].get("kernel_identity", {}), indent=1))
print("stop", json.dumps(doc.get("stop_conditions", {}), indent=1))
for nm in doc.get("step_order", []):
    s = doc["steps"].get(nm, {})
    f = s.get("fit_0p02") or {}
    d = s.get("deviation_vs_O") or {}
    i = s.get("increment") or {}
    o = s.get("outcome_vs_expectation") or {}
    print("%-16s n=%9s mu=%9.4f sig=%7.4f chi2/ndf=%6.2f conv=%s err_ok=%s rel_mu=%8.3f rel_sig=%8.3f inc_sig=%8.3f %s" % (
        nm, (s.get("run") or {}).get("n_entries"),
        f.get("mu") if f.get("mu") is not None else float("nan"),
        f.get("sigma") if f.get("sigma") is not None else float("nan"),
        f.get("chi2_ndf") if f.get("chi2_ndf") is not None else float("nan"),
        f.get("converged"), f.get("errors_valid"),
        d.get("rel_mu_pct") if d.get("rel_mu_pct") is not None else float("nan"),
        d.get("rel_sigma_pct") if d.get("rel_sigma_pct") is not None else float("nan"),
        i.get("increment_sigma_pp_central") if i.get("increment_sigma_pp_central") is not None else float("nan"),
        o.get("verdict")))
for base in ("Z2b", "Z4"):
    sc = doc.get("s_scan", {}).get(base)
    if not sc:
        continue
    print("scan", base, [(pt["s"], round(pt["rel_sigma_pct"], 3), round(pt["mu"], 4))
                         for pt in sc["points"]])
    print("   endpoints rel_mu", sc["endpoint_rel_mu_pct"], "rel_sigma",
          sc["endpoint_rel_sigma_pct"], "mono", sc["monotone_mu_decreasing"],
          sc["monotone_sigma_increasing"])
print("dth split", json.dumps(doc.get("s_scan", {}).get("dth_vs_energy_split_at_s_minus_1"), indent=1))
print("old kernel", json.dumps(doc.get("old_kernel_variant", {}), indent=1)[:1200])
pc = doc.get("per_cell_fits", {})
for nm, cells in pc.items():
    row = []
    for c in sorted(cells, key=lambda x: int(x)):
        v = cells[c]
        row.append(c + ":" + ("ERR" if "error" in v else "%.3f/%.3f" % (v["mu"], v["sigma"])))
    print("percell", nm, " ".join(row))
