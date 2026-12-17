import json,sys
v=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json"))
print("V2 top", list(v.keys()))
print("states", list(v.get("states",{}).keys()))
for s in ("jpsi","psi2s"):
    d=v["data_tables"][s]
    print(s,"table keys",list(d.keys()))
    c=d["cells"]
    k=sorted(c.keys())[0]
    print(s,k,"cell keys",list(c[k].keys()))
    print(s,k,"params",c[k].get("params"),"usable",c[k].get("usable"))
    print(s,"final",v["states"][s].get("final"))
u=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json"))
print("U4 cells keys",list(u["cells"].keys()))
up=u["cells"]["ups1s"]
k=sorted(up.keys())[0]
print("ups cell keys",list(up[k].keys()))
print("ups nominal",up[k]["nominal"].keys(),up[k]["nominal"]["params"])