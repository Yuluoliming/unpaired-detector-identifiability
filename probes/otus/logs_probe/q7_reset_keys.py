import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_calibration/results.json", encoding="utf-8"))
def find(o, path="", depth=0):
    if depth > 2: return
    if isinstance(o, dict):
        for k, v in o.items():
            if "reset" in str(k).lower():
                print("FOUND", path+"/"+str(k), type(v), (list(v.keys())[:8] if isinstance(v, dict) else ""))
            find(v, path+"/"+str(k), depth+1)
find(d)
print("\nall top keys:", list(d.keys()))
print("\nq5_reference keys:", list(d.get("q5_reference", {}).keys()))
print("\nq5_ref_summary top:", list(d.get("q5_reference_summary", {}).keys()))
