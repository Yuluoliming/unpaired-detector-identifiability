
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FULLTEXT_2026-11-04.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md"]:
    t=(R/f).read_text(encoding="utf-8",errors="ignore").splitlines()
    print("=== ",f)
    for i,l in enumerate(t,1):
        if "main.log" in l:
            print(i, l[:300])
