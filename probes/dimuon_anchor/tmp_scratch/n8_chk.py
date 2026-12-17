# -*- coding: utf-8 -*-
import re
p=open("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py",encoding="utf-8").read()
for m in re.finditer(r"def load_source|kind == \"text\"|def compare|def parse_paper",p):
    print(p[m.start():m.start()+1200])
    print("-----")
