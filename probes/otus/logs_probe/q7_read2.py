import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_calibration/results.json", encoding="utf-8"))
print("staged keys:", list(d["staged"].keys())[:6])
st = d["staged"]
for arm in st:
    print("="*20, arm)
    print(json.dumps(st[arm], indent=1)[:1200])
    break
print("\nq5_reference_summary:", json.dumps(d["q5_reference_summary"], indent=1)[:800])
print("\nsupplementary_diagnosis keys:", list(d["supplementary_diagnosis"].keys()) if isinstance(d["supplementary_diagnosis"], dict) else type(d["supplementary_diagnosis"]))
print(json.dumps(d.get("supplementary_diagnosis"), indent=1)[:1200])
