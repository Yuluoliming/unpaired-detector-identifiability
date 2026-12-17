# -*- coding: utf-8 -*-
import csv, os, re, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","catalog.csv"), encoding="utf-8-sig")))
def find(pat, fields=("标题","一句话结论"), rel=None):
    out=[]
    for r in rows:
        if rel and r["相关度"] not in rel: continue
        txt = " ".join(r[f] for f in fields)
        if re.search(pat, txt, re.I): out.append(r)
    return out
tests = {
 "muon+fast": r"muon.*(fast|simulat)|(fast|simulat).*muon",
 "track+fast": r"(track|tracking).*(fast|simulat|reconstr)|(fast|simulat).*track",
 "dataset/benchmark": r"dataset|benchmark|open data|public data",
 "paired": r"paired|pair|gen(e|erator)?[- ]level|truth[- ]level",
 "heavy tail": r"heavy[- ]?tail|long[- ]?tail|tail",
 "event-level corr": r"event[- ]level|correlat|joint",
 "two-sample/moment": r"two[- ]sample|moments|maximum likelihood|classifier|density ratio",
 "flow matching": r"flow matching|diffusion|normalizing flow|score[- ]based",
 "unfolding prior independence": r"prior[- ]independent|no prior|model[- ]independent",
 "muon resolution": r"muon.*(resolution|momentum scale)|momentum scale",
}
for k,pat in tests.items():
    hits = find(pat)
    print("==", k, len(hits))
    for r in hits[:12]:
        print("   ", r["编号"], r["相关度"], r["对象"][:10], r["标题"][:78])
