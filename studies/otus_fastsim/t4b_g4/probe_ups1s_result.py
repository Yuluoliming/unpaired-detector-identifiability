
import json, math
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p))
print("generated_at_utc", d["generated_at_utc"], "pending", d["pending"], "blocked", d["blocked"])
print("timestamps", d["timestamps"])
print("timing", d["timing_s"])
u = d["resonances"]["ups1s"]
print("n_pairs", u["n_pairs_noFSR"], u["n_pairs_FSR"], "acc", u["acceptance"]["n_acc_noFSR"], u["acceptance"]["n_acc_FSR"])
print("noFSR_composition", {k:u["noFSR_composition"][k] for k in ("n_zprior","n_e5_ups1s_v1","n_total")})
print("statuses", [ (c["label"], c["status"], c["n_gen_noFSR"], c["n_gen_FSR"], c["n_acc_noFSR"], c["n_acc_FSR"]) for c in u["cells"]])
for tier in ("all","eta_acc","anchor_acc"):
    t=u["pooled"][tier]
    print("TIER",tier,"n",t["n_pairs_noFSR"],t["n_pairs_FSR"],"nw",t["fits"]["modelA"]["noFSR"]["n_window"],t["fits"]["modelA"]["FSR"]["n_window"],"status",t["status"])
    for m in ("modelA","modelB"):
        print(" ",m,"dmu",t["dmu_over_mu"][m],"dsig",t["dsigma_over_sigma"][m])
    if tier=="anchor_acc":
        for m in ("modelA","modelB"):
            for s in ("noFSR","FSR"):
                f=t["fits"][m][s]
                print("  ABS",m,s,"mu",f.get("mu"),"+-",f.get("mu_err"),"sig",f.get("sigma"),"+-",f.get("sigma_err"),"nw",f.get("n_window"),"conv",f.get("converged"))
print("interp", u["pooled"]["anchor_acc"].get("interpretation"))
print("mixed", u.get("mixed_scope_reference") and {k:u["mixed_scope_reference"][k] for k in ("n_usable_slices","denominator_source")})
for c in (u.get("mixed_scope_reference") or {}).get("by_cell", []):
    if c["usable"]:
        print(" mixedcell",c["label"],"nw",c["n_window"],"muerrfrac",c["mu_err_frac"],"sigerrfrac",c["sigma_err_frac"],"ratio_mu",c["ratio_mu"],"ratio_sig",c["ratio_sigma"])
print("OTUS keys", list((u.get("otus_reference") or {}).keys()))
ot=u["otus_reference"]
for v in ot.get("variants",{}):
    vv=ot["variants"][v]
    print("OTUS",v,"n",vv.get("n_pairs"))
    for comp in ("vs_our_FSR","vs_our_noFSR"):
        print("  ",comp, vv["pooled"][comp]["dmu_over_mu"], vv["pooled"][comp]["dsigma_over_sigma"])
print("OTUS note", ot.get("note"))
