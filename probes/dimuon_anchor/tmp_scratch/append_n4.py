# -*- coding: utf-8 -*-
import json
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS.md")
t=p.read_text(encoding="utf-8")
t=t.replace("| N3 | Mapping rules and first mappings | TODO |","| N3 | Mapping rules and first mappings | DONE |")
t=t.replace("| N4 | Abstract + Introduction | TODO |","| N4 | Abstract + Introduction | DONE |")
b=json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n4_blocks.json").read_text(encoding="utf-8"))
t=t.rstrip()+"\n\n"+b["N3"].rstrip()+"\n\n"+b["N4"].rstrip()+"\n"
p.write_text(t,encoding="utf-8")
print("STATUS chars",len(t))
