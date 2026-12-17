# -*- coding: utf-8 -*-
import json, io
for n in (2, 4):
    try:
        d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/l4_out%d.json" % n, encoding="utf-8"))
    except Exception as e:
        print(n, "parse fail", e); continue
    print("=== part", n, "records:", len(d))
    for r in d[:3]:
        print(" ", r["pid"], r["relevance"], "|", r["topics"], "|", r["data_need"], "|", r["object"], "|", r["conclusion"][:50])
    print("  hist:", {k: sum(1 for r in d if str(r["relevance"]) == str(k)) for k in range(4)})
