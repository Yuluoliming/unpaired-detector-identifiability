
import json, pathlib
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
s5 = j["section_5_dR_composition"]
print("matching_purity:", json.dumps(s5["matching_purity"], ensure_ascii=False)[:1200])
print("dR_x_amb:", json.dumps(j["section_4_matching_ambiguity"]["dR_x_ambiguity_2x2"], ensure_ascii=False)[:900])
print("tight_x_dxy:", json.dumps(s5["caliber_B_tight_x_abs_dxy"], ensure_ascii=False)[:1200])
