
import json
u2 = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U2_generation.json", encoding="utf-8"))
print("U2 meta.driver_elapsed_s", u2["meta"].get("driver_elapsed_s"), "totals elapsed", u2["totals"].get("elapsed_wall_s"), u2["totals"].get("elapsed_wall_h"))
print("U2 wall semantics:", u2["meta"].get("wall_clock_semantics")[:100])
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json", encoding="utf-8"))
jr = d["resonances"]["jpsi"]
print("\n(ii) frames means per bin (jpsi, combined):")
for fr in ("onia","mumu","mumug"):
    b = jr["ii_frames"][fr]["bins"]
    print(" ", fr, [None if x is None else round(x["mean_1mx"],6) for x in b],
          "d(0_8 vs 15inf)", round(jr["ii_frames"][fr]["diff_0_8__vs__15_inf"]["z"] or 0,3))
print("\n(iii) acceptance means:")
for fr, v in jr["iii_acceptance"].items():
    print(" ", fr, [round(x,6) if x is not None else None for x in v["acc_means"]],
          "z(0_8vs15inf)", v["diff_0_8__vs__15_inf"]["z"])
print("\n(iv):")
print(" nompi bins means:", [None if x is None else round(x["mean_1mx"],6) for x in jr["iv_nompi"]["bins"]])
print(" iv_decision:", json.dumps({k: jr["iv_decision"][k] for k in ("delta","se","z","p") if k in jr["iv_decision"]}, default=str))
print(" a:", {k: jr["iv_decision"].get("unbiased_sample", {}).get(k) for k in ("delta","se","z","p")})
print(" k_variants.nompi:", json.dumps(d["k_variants"]["nompi"])[:400])
print("\n(v):", jr.get("v_conclusion"))
print("\nz onia:", d["z"]["onia_m_stats"])
print("z pre/post/ref:", {k: {kk: round(d["z"][k][kk],5) for kk in ("n","median","sigma68")} for k in ("pre","post","ref")})
print("z ks post:", d["z"]["ks_post_vs_ref"], "pre:", d["z"]["ks_pre_vs_ref"])
print("kernel file:", d["kernel_file"]["path"], d["kernel_file"]["size_bytes"], d["kernel_file"]["states"])
