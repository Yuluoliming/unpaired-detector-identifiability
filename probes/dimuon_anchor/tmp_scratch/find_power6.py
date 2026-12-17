# -*- coding: utf-8 -*-
from pathlib import Path
t=Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_paper_build_checks/deliverable_pdf_text.txt").read_text(encoding="utf-8",errors="ignore")
for i,line in enumerate(t.splitlines(),1):
    if "0.33" in line or "twelve" in line.lower() or "power" in line.lower() or "nuisance spread" in line:
        print(i,line.strip()[:400])
