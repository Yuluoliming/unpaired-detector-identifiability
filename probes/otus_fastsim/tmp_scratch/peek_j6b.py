
import json, pathlib
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
print("=== conclusion ===")
print(json.dumps(j["conclusion"], ensure_ascii=False, indent=1)[:2500])
print("=== proposed_proxy_cut ===")
print(json.dumps(j["proposed_proxy_cut"], ensure_ascii=False, indent=1)[:2500])
print("=== for_j10 ===")
print(json.dumps(j["for_j10"], ensure_ascii=False, indent=1)[:3000])
