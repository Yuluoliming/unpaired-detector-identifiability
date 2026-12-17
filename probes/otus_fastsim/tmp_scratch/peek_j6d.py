
import json, pathlib
j = json.loads((pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json")).read_text(encoding="utf-8"))
def short(v, n=160):
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "..."
print("### evidence")
for e in j["conclusion"]["evidence"]:
    print("-", e.get("quantity"), "=", e.get("value"), "|", e.get("source"), "|", e.get("path"))
print("### keys of sections")
for k in ("section_1_charge_deflection","section_2_grouped_dphi","section_3_deta_control","section_4_matching_ambiguity","section_5_dR_composition","t6_reconciliation","definitions","r3_test_exclusion","figures","traceability","inputs"):
    print(k, "->", list(j[k].keys()) if isinstance(j[k], dict) else type(j[k]).__name__)
print("### t6_reconciliation")
print(short(j["t6_reconciliation"], 1200))
print("### definitions")
print(short(j["definitions"], 800))
