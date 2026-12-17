import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
for name in ("jpsi","upsilon1s"):
    s = d["samples"][name]
    print("="*30, name)
    print("identity_error:", s.get("identity_error"))
    print("read1:", json.dumps(s.get("read1"), indent=1)[:1200])
    m = s.get("mass", {})
    print("mass keys:", list(m.keys())[:8] if isinstance(m, dict) else type(m))
    print("mass:", json.dumps(m, indent=1)[:800])
    c = s.get("calibration", {})
    print("calibration:", json.dumps(c, indent=1)[:700])
    b = s.get("budget", {})
    print("budget keys:", list(b.keys())[:10] if isinstance(b, dict) else type(b))
    print("budget:", json.dumps(b, indent=1)[:900])
