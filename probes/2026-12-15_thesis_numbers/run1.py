import importlib, sys
import numcheck as N
for m in sys.argv[1:]: importlib.import_module(m)
bad=[e for e in N.ENTRIES if not e["ok"]]
print(len(N.ENTRIES),"entries,",len(bad),"not ok; shift not caught:",sum(e["shifted_caught"] is False for e in N.ENTRIES))
for e in bad: print(e.get("line"),e["printed"],e["value"],e["source"][:120],e.get("problem",""))
