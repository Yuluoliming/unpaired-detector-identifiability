import re, os
files = ["T1_DATA_INVENTORY_REPORT.md", "T2_LITERATURE_REPORT.md", "T2b_LITERATURE_ADDENDUM_REPORT.md",
         "T3_DATA_VERIFICATION_REPORT.md", "T4_P0_REPORT.md", "T4b_FSR_REPORT.md", "T4c_REPORT.md",
         "T5_SKELETON_REPORT.md", "T6_REPORT.md", "T7a_REPORT.md", "T7b_STAGE1_REPORT.md",
         "T8a_REPORT.md", "T8a-r_REPORT.md", "T7b_STAGE2_REPORT.md"]
for f in files:
    p = os.path.join("docs", f)
    if not os.path.exists(p):
        print("MISSING " + f)
        continue
    t = open(p, encoding="utf-8").read().split("\n")
    head = [l for l in t[:16] if l.strip()]
    print("=== " + f)
    for l in head[:4]:
        print("   " + l[:150])
    m = [l for l in t if re.search(r"2026-11-0[5-9]", l)][:2]
    for l in m:
        print("   DATE> " + l[:120])