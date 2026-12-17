
import json, pathlib
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
def dump(name, o, n=2200):
    print("###", name)
    s = json.dumps(o, ensure_ascii=False)
    print(s[:n])
print("section1 keys:", list(j["section_1_charge_deflection"]["samples"].keys()))
s1 = j["section_1_charge_deflection"]["samples"]
for k,v in s1.items():
    print("--", k, list(v.keys())[:10])
    print(json.dumps(v, ensure_ascii=False)[:900])
dump("section3.overall", j["section_3_deta_control"]["overall"], 1200)
dump("section5.matching_cut_table", j["section_5_dR_composition"]["matching_cut_table"], 2600)
dump("section5.summary", j["section_5_dR_composition"]["summary"], 900)
dump("section4.dR_x_ambiguity_2x2", j["section_4_matching_ambiguity"]["dR_x_ambiguity_2x2"], 1200)
