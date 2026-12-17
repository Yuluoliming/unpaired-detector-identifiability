import json
from pathlib import Path
d = json.loads(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_prefix_vs_full.json").read_text(encoding="utf-8"))
for name, rec in d["records"].items():
    print("=== ", name)
    print(" prefix:", json.dumps(rec["prefix"])[:300])
    print(" full:", json.dumps(rec["full"])[:300])
    print(" ratio:", rec["n_rows_ratio_prefix_over_full"])
    print(" same_first_2m:", json.dumps(rec["same_first_2m_events"])[:400])
    print(" golden_check:", json.dumps(rec["golden_check"])[:300])
    pv = rec["prefix_vs_full"]
    print(" pv keys:", list(pv.keys())[:8])
