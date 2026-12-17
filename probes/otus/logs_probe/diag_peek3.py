import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/_reportcheck/results.json", encoding="utf-8"))
bs = d.get("blind_spots")
if isinstance(bs, list):
    for i, b in enumerate(bs):
        print(f"== blind spot {i+1} ==")
        print("claim:", str(b.get("claim"))[:1200])
        print("evidence:", str(b.get("evidence"))[:800])
        print()
ro = d.get("readouts", {})
print("readout keys:", list(ro.keys()))
