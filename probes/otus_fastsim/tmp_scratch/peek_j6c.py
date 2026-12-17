
import json, pathlib, sys
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
c = j["conclusion"]
print("type:", type(c).__name__)
print("repr:", repr(c)[:1500])
print("cut type:", type(j["proposed_proxy_cut"]).__name__)
print("cut repr:", repr(j["proposed_proxy_cut"])[:1800])
print("for_j10 repr:", repr(j["for_j10"])[:3000])
