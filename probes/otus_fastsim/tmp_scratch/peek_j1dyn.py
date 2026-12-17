
import json, pathlib
base = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t7a_j1_parts")
for n in ["N1_dynamo","N8_dynamo","F1_euler32_dynamo","_dynamo_env_repro"]:
    p = base / (n + ".json")
    if not p.exists():
        print("missing", n); continue
    j = json.loads(p.read_text(encoding="utf-8"))
    print("===", n, "status=", j.get("status"), "errtype=", j.get("error_type"))
    err = (j.get("error") or "").replace("\n", " ")
    print("err:", err[:800])
    print("unsup:", j.get("unsupported_ops"), "|", (j.get("unsupported_ops_note") or "")[:300])
