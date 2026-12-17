# -*- coding: utf-8 -*-
import re
raw=open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",encoding="utf-8").read()
for m in re.finditer(r"\\(section|subsection)\{([^}]*)\}",raw):
    line=raw.count("\n",0,m.start())+1
    print(line,m.group(1),m.group(2))
