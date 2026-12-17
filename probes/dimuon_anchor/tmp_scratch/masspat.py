# -*- coding: utf-8 -*-
import re
s=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/FIVE_ACCEPTED_2026-11-04.md",encoding="utf-8").read()
for m in re.finditer(r".{30}3\.0.{40}",s): print(repr(m.group(0)))
