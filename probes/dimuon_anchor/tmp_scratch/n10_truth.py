import glob,json,re
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json",encoding="utf-8"))
print("== multiseed rows")
for r in d["rows"]: print({k:r[k] for k in r if k!="rows"})
print("== search 3e-10 / 0.8%")
for f in glob.glob("docs/*.md")+glob.glob("deliverables/*.md"):
    try:t=open(f,encoding="utf-8",errors="ignore").read()
    except:continue
    for pat in ["3e-10","3\\times10^{-10}","0.8","0.16","1.00","3.01","10.0"]:
        pass
    if "3e-10" in t or "3\\times 10^{-10}" in t or "3\\times10^{-10}" in t:
        for m in re.finditer(r".{80}3(?:\\times)?\s*10\^?\{?-10.{80}",t): print(f,"|",m.group(0).replace("\n"," ")[:220])
