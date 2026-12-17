import re
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/r3_4_z_fixedgamma_2026-11-04.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/AUDIT_THIRD_ROUND_2026-11-04.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md"]:
    t=open(f,encoding="utf-8").read()
    for m in re.finditer(r"6/36|6 / 36|21/36|22--24|22.24",t):
        print("==",f); print(t[max(0,m.start()-500):m.start()+500].encode("unicode_escape").decode()[:1200])
