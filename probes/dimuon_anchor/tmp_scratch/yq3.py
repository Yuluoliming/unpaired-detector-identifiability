# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k,v in sorted(d["quantities"].items()):
    if k.startswith("two_truth") or k.startswith("ensemble"): print(k,v)
