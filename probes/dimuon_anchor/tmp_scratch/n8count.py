# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
ids=["occ_%04d"%i for i in list(range(418,615))+list(range(1040,1048))]
have=[r for r in d["results"] if r["quantity"] and 503<=r["line"]<=648]
print(len(have))
from collections import Counter
print(Counter(r["status"] for r in have))
print("line min/max",min(r["line"] for r in have),max(r["line"] for r in have))
# which of expected iDs not represented: compare anchor? results lacks occ id
