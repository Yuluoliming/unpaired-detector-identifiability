# -*- coding: utf-8 -*-
import csv,io,collections,re
rows=list(csv.DictReader(io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/venues.csv",encoding="utf-8-sig")))
def v(r): return (r["INSPIRE发表处"] or r["发表处"] or "").strip()
def kind(s):
    l=s.lower()
    if not s or "arxiv" in l or "preprint" in l or s=="—": return "preprint/未发表"
    if "cms-pas" in l or "pas" in l and "cms" in l: return "内部报告(PAS)"
    if "epj web conf" in l or "j.phys.conf" in l or "pos " in l or "iclr" in l or "workshop" in l: return "会议/ workshop"
    if re.search(r"(nature|phys\.? ?rev|eur\.? ?phys|jinst|scipost|sci\.? ?rep|chin\.? ?phys|nucl\.? ?instrum|mach\.? ?learn)",l): return "期刊"
    if re.match(r"^\(?\d{4}\)?$",s): return "信息不全"
    return "其他"
c=collections.Counter(kind(v(r)) for r in rows)
print(c)
for r in rows:
    k=kind(v(r))
    if k in ("信息不全","其他","内部报告(PAS)"): print(k,r["编号"],v(r))
print("\njournals:")
for r in rows:
    if kind(v(r))=="期刊": print(r["编号"],v(r))
