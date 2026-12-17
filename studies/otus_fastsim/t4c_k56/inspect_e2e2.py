# -*- coding: utf-8 -*-
import json, os, sys
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
HERE = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56")
d = json.load(open(os.path.join(HERE, "e2e_K6.json")))
r = d["resonances"]["jpsi"]
print("summary dmu", json.dumps(r["summary"]["dmu_over_mu_range"], default=str)[:600])
print("summary dsigma", json.dumps(r["summary"]["dsigma_over_sigma_range"], default=str)[:600])
print("ratio", json.dumps({k: r["summary"][k] for k in ("ratio_mu_max", "ratio_sigma_max")}, default=str)[:800])
c = [x for x in r["cells"] if x["label"] == "e0p0"][0]
print("cell e0p0 keys", sorted(c.keys()))
print("anchor", json.dumps(c.get("anchor"), default=str)[:800])
print("ratio fields", json.dumps({k: c[k] for k in c if k.startswith("ratio")}, default=str)[:800])
print("moments", json.dumps(c.get("moments"), default=str)[:600])
print("paired", json.dumps(c["dmu_over_mu"]["modelA"].get("paired"), default=str)[:400])
k5 = json.load(open(os.path.join(HERE, "e2e_K5.json")))
print("k5 top keys", list(k5["kinematics"]["jpsi"].keys()))
print(json.dumps({k: v for k, v in k5["kinematics"]["jpsi"].items() if k not in ("sides",)}, default=str)[:800])
print("k5 peaks keys", list(k5["peaks"]["jpsi"].keys()))
print(json.dumps(k5["peaks"]["jpsi"].get("summary", {}), default=str)[:900])
