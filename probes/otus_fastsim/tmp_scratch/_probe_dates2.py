import os, re
files = ["T3_STATUS.md", "T3_DATA_VERIFICATION_REPORT.md", "T4_STATUS.md", "T4b_STATUS.md", "T4c_STATUS.md",
         "T6_STATUS.md", "T7a_STATUS.md", "T7b_STAGE1_REPORT.md", "T7b_STAGE2_REPORT.md", "T8a_STATUS.md",
         "T8a-r_STATUS.md", "T5_STATUS.md", "T2b_STATUS.md"]
for f in files:
    p = os.path.join("docs", f)
    if not os.path.exists(p):
        print("MISSING " + f); continue
    t = open(p, encoding="utf-8").read().split("\n")
    print("=== " + f + "  (" + str(len(t)) + " lines)")
    hits = [l for l in t[:25] if re.search(r"2026-11|日期|完成", l)][:4]
    for l in hits:
        print("   " + l[:170])