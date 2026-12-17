
import json, pathlib, subprocess, sys
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
print("top keys:", list(j.keys()))
def g(*ks):
    o = j
    for k in ks:
        o = o[k]
    return o
for k in ("schema","task","conclusion","created_utc"):
    if k in j: print(k, "=", json.dumps(j[k], ensure_ascii=False)[:400])
