
import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4\E4_prior_provenance.json", encoding="utf-8"))
print("top keys:", list(d))
print(json.dumps(d["zwriter_v2"], ensure_ascii=False, indent=1)[:1200])
print(json.dumps(d["dimuon_zprior"], ensure_ascii=False)[:600])
print(json.dumps(d["ups1s_anchor"]["mass"]), d["ups1s_anchor"]["n"], d["ups1s_anchor"]["mass_spread_p1_p99_MeV"], d["ups1s_anchor"]["mass_frac_below_9p3"])
print(json.dumps(d["ups1s_otus_2026_08"]["mass_tail_frac"], ensure_ascii=False))
print(json.dumps(d["ups1s_consistency"]["ks_2samp"], ensure_ascii=False))
f = d["_meta"]
print(f)
a = d["ups1s_otus_2026_08"]["attrs"]
print({k: a[k] for k in list(a)[:6]})
print("attr keys n =", len(a))
