for f in ["C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/AUDIT_THIRD_ROUND_2026-11-04.md"]:
    for i,l in enumerate(open(f,encoding="utf-8"),1):
        if "1.9" in l and "3.2" in l: print(i,l[:600])
