import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U3_kernel.json",encoding="utf-8"))
j=d["resonances"]["jpsi"]
print("i_bins:", json.dumps(j["i_pt_bins_onium_frame"], indent=1))
print("combined bins:", json.dumps(j["i_pt_bins_onium_frame_combined"], indent=1))
print("ii onia bins:", json.dumps(j["ii_frames"]["onia"]["bins"], indent=1))
print("iii acc:", json.dumps(j["iii_acceptance"]["onia"], indent=1)[:800])
print("n_eff:", j["n_eff"], "pass:", j["n_eff_pass"], "blocked:", j["blocked_bins"])
print("k_variants:", json.dumps(d["k_variants"], indent=1))
print("kernel_file:", json.dumps(d["kernel_file"], indent=1))
print("blocked_bins:", json.dumps(d["blocked_bins"], indent=1))
print("fallback_policy:", d["fallback_policy"])
print("meta:", json.dumps(d["meta"], indent=1))
