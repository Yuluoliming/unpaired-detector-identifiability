import json,sys
sys.stdout.reconfigure(encoding="utf-8")
p=r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\L8_fsroff_world.json"
d=json.load(open(p,encoding="utf-8"))
s=d["states"]["jpsi"]
print("wall", s["wall_s"], "valid", json.dumps(s["validation"],indent=1))
for arm in ("A_fsr_on","B_fsroff_kernel"):
  a=s["arms"][arm]
  print("==",arm,"t",a["timing_s"],"nO",a["n_entries_O"],"nE",a["n_entries_E"],"sumwO",round(a["sumw_O"],1),"sumwE",round(a["sumw_E"],1))
  for v in ("merged","v7style"):
    x=a[v]
    if not x: print(v,None); continue
    print(" ",v, "rel", x.get("rel_mu_pct"), x.get("rel_sigma_pct"), "O",x["O"].get("mu"),x["O"].get("sigma"),"E",x["E"].get("mu"),x["E"].get("sigma"), "obj",x["O"].get("objective"),x["E"].get("objective"))
  b=a["bootstrap"]
  print("  boot", b["rel_mu_pct"], b["rel_sigma_pct"])
print("diff v7style", s["difference"]["v7style"])
print("diff bootstrap", json.dumps(s["difference"]["bootstrap_difference_unpaired"]["d_rel_sigma_pct"]))
print("ref7", json.dumps(s["documented_reference_v7"]))
