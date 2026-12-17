# -*- coding: utf-8 -*-
from pathlib import Path
import re
lines=Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8").splitlines()
for i,l in enumerate(lines,1):
    if re.match(r"\\(section|subsection)\*?\{",l.strip()):
        print(i,l.strip()[:100])
