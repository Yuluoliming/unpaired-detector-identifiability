import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"))["windows"]["0.15"]
print(json.dumps({k:v for k,v in d.items() if k!="gauge"},indent=1))
f=d["floor"];i=d["identity"];m=d["model"]
for k in f:
    hr=(i[k]-f[k])/f[k] if f[k] else None
    print(k,"floor",round(f[k],6),"ident",round(i[k],6),"model",round(m[k],6),"headroom",round(hr,2) if hr else None,"closed%",round(100*(1-d["gauge"][k]),2))
