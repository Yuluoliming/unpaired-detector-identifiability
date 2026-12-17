
import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json", encoding="utf-8"))
for st in ("jpsi","psi2s","ups1s"):
    r = d["resonances"][st]
    print(st, "pass", r.get("n_eff_pass"), "blocked", r.get("blocked_bins"), "target", r.get("n_eff_target"))
    print("  i_bins neff:", [None if s is None else round(s.get("neff") or -1) for s in r["i_pt_bins_onium_frame"]])
def short(o, depth=0):
    if isinstance(o, dict):
        return {k: short(v, depth+1) for k,v in o.items()}
    if isinstance(o, list):
        return [short(v, depth+1) if not isinstance(v,(int,float,str,type(None))) else v for v in o[:8]]
    if isinstance(o, (int,float,str,type(None))): return o
    return type(o).__name__
z = d["z"]
print("Z pre:", short(z.get("pre")))
print("Z post:", short(z.get("post")))
print("Z ref:", short(z.get("ref")))
print("Z ks_post:", short(z.get("ks_post_vs_ref")))
print("Z ks_pre:", short(z.get("ks_pre_vs_ref")))
print("Z median shift:", short(z.get("median_shift_post_minus_ref")))
print("Z sigma68 ratio:", short(z.get("sigma68_ratio_post_over_ref")))
print("Z window:", z.get("window"))
print("Z ref_path:", z.get("ref_path"))
print("Z onia:", z.get("onia_m_stats"))
# z pre/post hist not huge:
print("m_pre_hist len", len(z["m_pre_hist"]), "edges", z["m_pre_hist_edges"][:3], z["m_pre_hist_edges"][-1])
