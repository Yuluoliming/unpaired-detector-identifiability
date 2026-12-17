# -*- coding: utf-8 -*-
s=open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/tail_sweep.json",encoding="utf-8").read()
import re
print(re.findall(r'\"f_tail\":\s*\"([0-9.]+)\"',s))
