
import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p))
u = d["resonances"]["ups1s"]
print("PER-CELL ok/lowstat:")
for c in u["cells"]:
    if c["status"] in ("ok","low_statistics","unconverged"):
        print(c["label"], c["status"], "nw", [c["fits"][m][s]["n_window"] for m in ("modelA","modelB") for s in ("noFSR","FSR")],
              "dmuA", c["dmu_over_mu"]["modelA"], "dmuB", c["dmu_over_mu"]["modelB"],
              "dsigA", c["dsigma_over_sigma"]["modelA"], "dsigB", c["dsigma_over_sigma"]["modelB"])
# ranges over ok
ok=[c for c in u["cells"] if c["status"]=="ok"]
for m in ("modelA","modelB"):
    dm=[c["dmu_over_mu"][m]["value"] for c in ok if c["dmu_over_mu"][m]]
    ds=[c["dsigma_over_sigma"][m]["value"] for c in ok if c["dsigma_over_sigma"][m]]
    print(m,"n_ok",len(ok),"dmu range",min(dm),max(dm),"dsig range",min(ds),max(ds))
ot=d["otus_reference"]
print("OTUS top keys", list(ot.keys()))
for vn,v in ot["variants"].items():
    print("variant",vn,"n",v.get("n_pairs"),"nacc",v.get("n_acc"))
    for comp in ("vs_our_FSR","vs_our_noFSR"):
        t=v["pooled"][comp]
        print(" ",comp,"dmuA",t["dmu_over_mu"]["modelA"],"dmuB",t["dmu_over_mu"]["modelB"],"dsigA",t["dsigma_over_sigma"]["modelA"],"dsigB",t["dsigma_over_sigma"]["modelB"],"nw",t["fits"]["modelA"]["noFSR"]["n_window"],t["fits"]["modelA"]["FSR"]["n_window"])
print("note", ot.get("note"))
print("otom cells ok", [(c["label"],c["status"]) for c in ot["variants"]["anchor_acc"]["per_cell_vs_our_FSR"] if c["status"]=="ok"][:20])
