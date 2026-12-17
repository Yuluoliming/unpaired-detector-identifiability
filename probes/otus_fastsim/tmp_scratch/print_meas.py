import json
def fmt(x):
    if x is None: return "None"
    return "%.4g" % float(x)
M = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json"
with open(M, encoding="utf-8") as f:
    d = json.load(f)
cs = d["proxy_cut_scan"]
print("proxy_cut_scan keys:", list(cs.keys()))
for cal in ("A", "B"):
    print("caliber", cal)
    for r in cs["by_caliber"][cal]:
        print("  t=%-6s n_tt=%-8d n_ref=%-8d s68_tt=%s s68_ref=%s ratio=%s fgt_tt=%s fgt_ref=%s frac_ratio=%s ret_tt=%s ret_ref=%s"
              % (r["threshold_cm"], r["n_tt"], r["n_ref"],
                 fmt(r["dphi_tt"]["sigma68"]), fmt(r["dphi_ref"]["sigma68"]),
                 fmt(r.get("sigma68_ratio")), fmt(r["dphi_tt"]["frac_abs_gt_0p01"]),
                 fmt(r["dphi_ref"]["frac_abs_gt_0p01"]), fmt(r.get("frac_ratio")),
                 fmt(r.get("retained_fraction_tt")), fmt(r.get("retained_fraction_ref"))))
print("ambiguity by_caliber:")
for cal in ("A", "B"):
    b = d["matching_ambiguity"]["by_caliber"][cal]
    print(cal, json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "dphi"} for k, v in b.items() if isinstance(v, dict)}, ensure_ascii=False)[:2000])
print("figures:", json.dumps(d.get("figures"), ensure_ascii=False)[:1000])
