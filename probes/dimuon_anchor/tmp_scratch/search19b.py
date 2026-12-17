import re
t=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/AUDIT_THIRD_ROUND_2026-11-04.md",encoding="utf-8").read()
for m in re.finditer(r"1\.9",t):
    print("---"); print(t[max(0,m.start()-300):m.start()+300])
