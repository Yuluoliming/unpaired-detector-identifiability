import json, sys, os
p = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U1_k5_recheck.json"
d = json.load(open(p, encoding="utf-8"))
print("FILE", p, "bytes", os.path.getsize(p))
print("TOP KEYS", sorted(d.keys()))
print("RUNTIME_S", d.get("runtime_s"))
print("NOTES", json.dumps(d.get("notes"), ensure_ascii=False, indent=1)[:2000])
print("HEADLINE", json.dumps(d.get("headline"), ensure_ascii=False, indent=1))
print("REPRO", json.dumps({k: v for k, v in d.get("reproduction", {}).items() if k != "mismatch_examples"}, ensure_ascii=False, indent=1)[:3000])
print("COMMON", json.dumps(d.get("common_measured_set"), ensure_ascii=False, indent=1)[:3000])
print("SURV", json.dumps(d.get("original_22_survival", {}).get("by_variant"), ensure_ascii=False, indent=1)[:2500])
lost = d.get("original_22_survival", {}).get("by_variant", {}).get("filter_all", {}).get("lost_entries", [])
print("LOST_FILTER_ALL", json.dumps(lost, ensure_ascii=False, indent=1)[:2500])
print("LOST_BOOTSTRAP", json.dumps(d.get("original_22_survival", {}).get("by_variant", {}).get("bootstrap", {}).get("lost_entries", []), ensure_ascii=False, indent=1)[:2500])
print("CELLS_LOST", json.dumps(d.get("cells_lost_to_storage_cut"), ensure_ascii=False, indent=1)[:3000])
print("DEGEN", json.dumps(d.get("degenerate_reference_fits_with_storage_cut"), ensure_ascii=False, indent=1)[:1500])
print("LOWSTAT", json.dumps(d.get("ref_lowstat_switch_cells_with_storage_cut"), ensure_ascii=False, indent=1)[:1500])
bm = d.get("bootstrap_meta")
if bm:
    tm = sorted(bm.get("timings_s", {}).items(), key=lambda kv: -kv[1])
    print("BOOT_META", json.dumps({k: v for k, v in bm.items() if k not in ("cells", "timings_s")}, ensure_ascii=False))
    print("BOOT_N_CELLS", bm.get("n_cells_bootstrapped"))
    print("BOOT_TIMINGS_TOP", json.dumps(tm[:12], indent=1))
    print("BOOT_TIMINGS_TOTAL_S", round(sum(bm.get("timings_s", {}).values()), 1))
    bad = [(k, v) for k, v in bm.get("cells", {}).items() if v.get("n_invalid") or v.get("n_degenerate")]
    print("BOOT_CELLS_WITH_INVALID_OR_DEGEN", json.dumps(bad[:30], indent=1)[:3000])
bd = d.get("bootstrap_diagnostics")
if bd:
    print("BOOT_DIAG_SUMMARY", json.dumps(bd.get("summary"), indent=1))
    ents = bd.get("entries", [])
    rb = [e for e in ents if e.get("ratio_bootstrap_over_k5_mu")]
    print("BOOT_DIAG_N", len(ents), "RATIO_N", len(rb))
    for st in ("jpsi", "psi2s", "ups1s"):
        rs = [e["ratio_bootstrap_over_k5_mu"] for e in rb if e["state"] == st]
        if rs:
            rs2 = sorted(rs)
            print("  ratio", st, "n", len(rs), "median", round(rs2[len(rs2)//2], 3), "min", round(rs2[0], 3), "max", round(rs2[-1], 3))
vs = d.get("variants", {})
for v, vv in vs.items():
    print("VARIANT", v, "n_measured", vv.get("n_measured"), "scopes", json.dumps(vv.get("by_scope"), ensure_ascii=False)[:600])
for v in vs:
    ge = vv = vs[v]
    ents = vv.get("entries_abs_pull_ge_3") or []
    print("GE3_LIST", v, len(ents), json.dumps(ents[:40], ensure_ascii=False)[:1800])
