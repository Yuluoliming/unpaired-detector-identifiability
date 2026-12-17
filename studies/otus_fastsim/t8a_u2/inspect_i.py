
import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json", encoding="utf-8"))
for st in ("jpsi","psi2s","ups1s"):
    r = d["resonances"][st]
    print("==", st, "bin0 keys:", list(r["i_pt_bins_onium_frame"][0].keys()))
    for b, s in zip((0,1,2), r["i_pt_bins_onium_frame"]):
        if s is None:
            print("  bin", b, None); continue
        print("  bin%d " % b + " ".join("%s=%.6g" % (k, v) for k, v in s.items() if isinstance(v, (int, float))))
    print("  n_eff:", [None if v is None else round(v,1) for v in r["n_eff"]], "fallback:", r["i_fallback_bin_used"])
