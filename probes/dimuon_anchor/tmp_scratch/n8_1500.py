# -*- coding: utf-8 -*-
import re
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_shape_loss.py").read_text(encoding="utf-8")
for i,l in enumerate(p.splitlines(),1):
    if "1500" in l: print(i,repr(l))
