import json
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v22_tight.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v17_jpsi_only.json"]:
    d=json.load(open(p))
    print("==",p)
    def walk(o,pre=""):
        if isinstance(o,dict):
            for k,v in o.items():
                if "sig" in k.lower() or "cap" in k.lower() or k in ("version","name","checkpoint"):
                    print(" ",pre+k,"=",v if not isinstance(v,(dict,list)) else str(v)[:300])
                elif isinstance(v,(dict,list)) and len(pre)<20: walk(v,pre+k+".")
    walk(d)
print("== z tail ==")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json"))
for k in ["mass_independence","verdict","per_eta_summary"]:
    print(k, json.dumps(d.get(k))[:1200])
print(json.dumps({k:v for k,v in d.items() if k not in ("per_eta","inclusive")})[:1500])
print("== v26 era ==")
print(json.dumps(json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_era_numbers.json")),indent=1)[:3000])
