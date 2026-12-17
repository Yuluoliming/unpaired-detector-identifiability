import importlib, sys
import numcheck as N
for m in ("e1_diagnosis","e2_boundary","e3_kernel","e4_fit","e5_data","e6_rest"): importlib.import_module(m)
u=N.uncovered()
print(len(N.ENTRIES),"entries; not ok",sum(not e["ok"] for e in N.ENTRIES),"; uncovered",len(u))
lo,hi=int(sys.argv[1]),int(sys.argv[2])
cur=None; buf=[]
L=N.RAW.split("\n")
from collections import OrderedDict
d=OrderedDict()
for l,t,p in u:
    if lo<=l<=hi: d.setdefault(l,[]).append(t)
for l,t in d.items(): print(l,"|",", ".join(t),"|",L[l-1].strip()[:int(sys.argv[3]) if len(sys.argv)>3 else 130])
