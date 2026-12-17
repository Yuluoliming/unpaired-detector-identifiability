import json, numpy as np, datetime as dt
# G1
g1 = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G1_settings_test.json", encoding="utf-8"))
off = g1["control_test"]["runs"]["qed_off"]; on = g1["control_test"]["runs"]["qed_on"]
print("G1 m<3.0 off/on", off.get("frac_below_3p0"), on.get("frac_below_3p0"), "photons", on.get("mean_n_fsr_gamma"))
# G3 rows
for s in ("jpsi", "psi2s", "ups1s"):
    d = np.load(rf"D:/otus_program_data/otus_fastsim/priors/fsr_v1/{s}_fsr_v1.npz")
    print(s, "rows", len(d["m"]))
# driver total
lines = open(r"D:/otus_program_data/otus_fastsim/priors/fsr_v1/driver.log", encoding="utf-8").read().strip().splitlines()
def ts(x): return dt.datetime.strptime(x.split(" ")[-1], "%Y-%m-%dT%H:%M:%SZ")
start = ts(lines[0]); end = ts(lines[-1])
print("G3 start", start, "end", end, "wall_s", (end-start).total_seconds())
# G4
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
def v(x, k): return x[k]["value"]
for s in ("jpsi", "psi2s", "ups1s"):
    r = d["resonances"][s]
    for tier in ("all", "anchor_acc"):
        P = r["pooled"][tier]
        a = P["modelA"]; b = P["modelB"]
        print(s, tier, "nA", a["dmu_over_mu"]["stat_err"], "dmu A %.5f%%" % (100*v(a,"dmu_over_mu")),
              "dsig A %.3f%%" % (100*v(a,"dsigma_over_sigma")), "dmu B %.5f%%" % (100*v(b,"dmu_over_mu")),
              "dsig B %.3f%%" % (100*v(b,"dsigma_over_sigma")),
              "totA mu %.5f%% sig %.3f%%" % (100*a["dmu_over_mu"]["total_err"], 100*a["dsigma_over_sigma"]["total_err"]))
u = d["resonances"]["ups1s"]
ok = [c for c in u["cells"] if c["status"] == "ok"]
print("ups cells ok", len(ok), "insuff", 16-len(ok))
for M in ("modelA","modelB"):
    dm = [100*c["dmu_over_mu"][M]["value"] for c in ok]
    ds = [100*c["dsigma_over_sigma"][M]["value"] for c in ok]
    print("up cells", M, "dmu [%.3f, %.3f]" % (min(dm), max(dm)), "dsig [%.2f, %.2f]" % (min(ds), max(ds)))
dm = [(100*c["dmu_over_mu"]["modelA"]["value"], c["label"]) for c in ok if (c["fits"]["modelA"]["noFSR"] or {}).get("n_window",0) >= 2000]
print("ups cells nwin>=2000 dmu", sorted((round(a,3), b) for a,b in dm))
# G5
g5 = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G5_fsr_selfcheck.json", encoding="utf-8"))
print("G5 keys", list(g5))
ks = g5.get("kinematics_ks") or g5.get("kinematics")
print(json.dumps(g5.get("summary", g5.get("max_kinematic_ks")), ensure_ascii=False)[:400])
