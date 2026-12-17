# -*- coding: utf-8 -*-
import re
import sys
sys.path.insert(0,"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools")
import extract_paper_numbers as E
s="pushing $W_1$ to 3.57. Both"
print([ (m.start(),m.group(0)) for m in E.PLAIN_RE.finditer(s)])
s2="pushing\n$W_1$ to 3.57. Both"
print([ (m.start(),m.group(0)) for m in E.PLAIN_RE.finditer(s2)])
