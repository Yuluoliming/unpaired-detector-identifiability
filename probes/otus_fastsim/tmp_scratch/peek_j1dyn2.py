
import json, pathlib
base = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t7a_j1_parts")
for n in ["N1_dynamo","F1_euler32_dynamo"]:
    j = json.loads((base / (n + ".json")).read_text(encoding="utf-8"))
    err = (j.get("error") or "")
    print("===", n, "len", len(err))
    print(err[-1800:])
