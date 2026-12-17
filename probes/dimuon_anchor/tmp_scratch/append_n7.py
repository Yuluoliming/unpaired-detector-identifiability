# -*- coding: utf-8 -*-
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS.md")
s=p.read_text(encoding="utf-8")
old="| N7 | Which cells / Model capacity / benchmark table | TODO |"
new="| N7 | Which cells / Model capacity / benchmark table | DONE |"
assert s.count(old)==1, s.count(old)
s=s.replace(old,new)
block=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/n7_block.md").read_text(encoding="utf-8")
s=s.rstrip("\n")+"\n\n"+block
p.write_text(s,encoding="utf-8")
print("appended",len(block),"chars; STATUS",len(s))
