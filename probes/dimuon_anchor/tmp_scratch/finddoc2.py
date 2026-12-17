# -*- coding: utf-8 -*-
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_REPORT_2026-11-04.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md"]:
    s=open(f,encoding="utf-8",errors="ignore").read()
    for p in ["full-chain injection","19.6","one third","1.47"]:
        i=s.find(p)
        if i>=0: print("==",f,p); print(s[max(0,i-500):i+500])
