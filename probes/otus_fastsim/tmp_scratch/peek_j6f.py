
import json, pathlib
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
s1 = j["section_1_charge_deflection"]
print("slopes:", json.dumps(s1["samples"]["ttbar_B_charge"]["slopes"], ensure_ascii=False))
print("slopes A:", json.dumps(s1["samples"]["ttbar_A_charge"]["slopes"], ensure_ascii=False)[:600])
print("slopes refB:", json.dumps(s1["samples"]["ref_B_charge"]["slopes"], ensure_ascii=False)[:600])
print("slopes refA:", json.dumps(s1["samples"]["ref_A_charge"]["slopes"], ensure_ascii=False)[:600])
print("slopes wjets:", json.dumps(s1["samples"]["wjets_B_charge"]["slopes"], ensure_ascii=False)[:600])
print("s1 definition:", json.dumps(s1["definition"], ensure_ascii=False)[:500])
t = j["section_5_dR_composition"]["matching_cut_table"]
print("cut rows:", [(r["definition"], r.get("retained_fraction_tt"), r.get("retained_fraction_ref"), r.get("sigma68_ratio"), r.get("std_ratio")) for r in t])
print("tight_match keys:", list(j["section_5_dR_composition"]["tight_match"].keys()))
print("tight_match json:", json.dumps(j["section_5_dR_composition"]["tight_match"], ensure_ascii=False)[:1200])
print("dR bins:", json.dumps(j["section_5_dR_composition"]["by_dR"], ensure_ascii=False)[:1500])
