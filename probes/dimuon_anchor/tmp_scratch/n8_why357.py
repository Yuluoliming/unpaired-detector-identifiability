# -*- coding: utf-8 -*-
import re
from pathlib import Path
raw=Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
i=raw.find("to 3.57")
print(i, repr(raw[i-40:i+30]))
import sys
sys.path.insert(0,"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools")
import extract_paper_numbers as E
txt=E.mask_command_args(E.mask_comments(raw))
print("masked",repr(txt[i-40:i+30]))
for m in E.PLAIN_RE.finditer(txt):
    if abs(m.start()-i)<40:
        print("match",m.start(),repr(m.group(0)))
