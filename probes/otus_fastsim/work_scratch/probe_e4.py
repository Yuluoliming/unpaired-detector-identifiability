import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E4_prior_provenance.json",encoding="utf-8"))
u=d["ups1s_comparison"]
print("otus.mass_tail_frac:", json.dumps(u["otus"]["mass_tail_frac"],ensure_ascii=False))
print("anchor.frac_below_9p3:", u["anchor"]["frac_mass_below_9p3"], "spread:", u["anchor"]["mass_spread_p1_p99_MeV"])
print("otus.frac_below_9p3:", u["otus"]["frac_mass_below_9p3"])
print("ks:", json.dumps(u["ks_2samp"],ensure_ascii=False)[:600])
print("verdict_evidence:", json.dumps(u["verdict_evidence"],ensure_ascii=False)[:800])
print("zpriors keys:", list(d["zpriors_dir"].keys()))