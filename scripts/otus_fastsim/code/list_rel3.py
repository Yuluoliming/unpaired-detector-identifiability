# -*- coding: utf-8 -*-
import csv, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "l4_out1.csv"), encoding="utf-8-sig")))
for n in (2, 3, 4):
    rows += list(csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "l4_out%d.csv" % n), encoding="utf-8-sig")))
three = [r for r in rows if str(r["relevance"]).strip() == "3"]
print("total rel3", len(three))
for r in sorted(three, key=lambda r: r["pid"]):
    print("%s | %s | %s | %s" % (r["pid"], r["topics"], r["object"], r["title"][:64]))
    print("     ->", r["conclusion"][:78])
