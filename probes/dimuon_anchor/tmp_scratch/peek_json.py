import json,sys
for f in sys.argv[1:]:
 d=json.load(open(f))
 print('\n##',f); print(json.dumps(d,indent=1)[:5000])
