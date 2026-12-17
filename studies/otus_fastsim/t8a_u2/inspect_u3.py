
import json, os, numpy as np
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json"
d = json.load(open(p, encoding="utf-8"))
print("TOP KEYS:", list(d.keys()))
print("blocked_bins:", json.dumps(d.get("blocked_bins"), ensure_ascii=False))
print("fallback_policy:", json.dumps(d.get("fallback_policy"), ensure_ascii=False))
print("fallback_policy_note:", json.dumps(d.get("fallback_policy_note"), ensure_ascii=False))
print("kernel_file:", json.dumps(d.get("kernel_file"), ensure_ascii=False))
for st in ("jpsi","psi2s","ups1s"):
    r = d["resonances"][st]
    print("\n==", st, "keys:", list(r.keys()))
    print(" n_events", r.get("n_events"), "sumw", r.get("sumw"), "wall", r.get("wall_s"))
    print(" unbiased_neff", r.get("i_unbiased_neff"))
    print(" combined_neff", r.get("i_combined_neff"))
    print(" decision", json.dumps(r.get("i_decision"), ensure_ascii=False)[:400])
    prov = r.get("n_eff_provenance")
    if prov:
        for b in prov:
            print("  prov bin", b.get("bin"), "n_entries", b.get("n_entries"), "sumw", b.get("sumw"), "neff", b.get("n_eff"), "per_sample", json.dumps(b.get("per_sample"))[:300])
    print(" ii_frames:", json.dumps(r.get("ii_frames"), ensure_ascii=False)[:900])
    print(" iii_acc:", json.dumps(r.get("iii_acceptance"), ensure_ascii=False)[:900])
    print(" iv_decision:", json.dumps(r.get("iv_decision"), ensure_ascii=False)[:600])
    if "v_conclusion" in r: print(" v_conclusion:", json.dumps(r["v_conclusion"], ensure_ascii=False)[:600])
    print(" iv_nompi:", json.dumps(r.get("iv_nompi"), ensure_ascii=False)[:600])
    print(" iv_other_qed:", json.dumps(r.get("iv_split_other_qed"), ensure_ascii=False)[:500])
z = d["z"]
print("\n== Z keys:", list(z.keys()))
print(" onia_m_stats:", json.dumps(z.get("onia_m_stats"), ensure_ascii=False))
print(" kernel_n_eff:", z.get("kernel_n_eff"), "kernel_bins:", json.dumps(z.get("kernel_bins"))[:300])
print(" mass_table:", json.dumps(z.get("mass_table"), ensure_ascii=False)[:500])
print(" z_shape:", json.dumps(z.get("z_shape"), ensure_ascii=False)[:1500])
print(" sample:", json.dumps(z.get("sample"), ensure_ascii=False)[:400])
print("\nmeta:", json.dumps(d.get("meta"), ensure_ascii=False)[:1200])
print("\ncriteria:", json.dumps(d.get("criteria"), ensure_ascii=False)[:800])
print("\nk_variants:", json.dumps(d.get("k_variants"), ensure_ascii=False)[:800])
print("\nacceptance_caveat:", json.dumps(d.get("acceptance_caveat"), ensure_ascii=False)[:800])
npz = r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz"
print("\nnpz exists", os.path.exists(npz), os.path.getsize(npz) if os.path.exists(npz) else None)
z2 = np.load(npz)
ks = sorted(z2.keys())
print("npz nkeys", len(ks))
print([k for k in ks if k.startswith("23__")])
print([k for k in ks if k.startswith("100443__")])
