
import json, os
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U2_generation.json"
d = json.load(open(p, encoding="utf-8"))
print("status:", d["status"])
print("totals keys:", list(d["totals"].keys()))
for k, v in d["totals"].items():
    if not isinstance(v, (dict, list)):
        print("  ", k, "=", v)
for s, v in d["samples"].items():
    an = v["anomaly_counts"]
    an_nz = {kk: vv for kk, vv in an.items() if vv}
    print("\n%s: stored=%d req=%d gen=%d sumw=%.4g wall=%.1fs(%.2fh) multi_hard=%d(%.4f%%)" % (
        s, v["events_stored"], v["events_requested"], v["events_generated"], v["sumw"],
        v["wall_clock_s"], v["wall_clock_h"], v["multi_hard_count"], 100*v["multi_hard_ratio"]))
    print("  anomaly:", v["anomaly_ratio"], an_nz)
    print("  pt bins edges:", v["pt_bins_edges"])
    print("  pt counts:", v["pt_bin_counts"])
    print("  pt sumw:", [round(x,1) if x is not None else None for x in v["pt_bin_sumw"]])
    print("  pt neff:", [round(x,1) if x is not None else None for x in v["pt_bin_neff"]])
    print("  npz:", v["npz"], "| status:", v["status"])
