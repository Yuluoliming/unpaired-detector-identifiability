import json,hashlib,sys,os
which=sys.argv[1]
base=r"D:\otus_program_data\fgrev1_kit"+("\smoke" if which=="smoke" else "")
man=json.load(open(r"payload/inputs_sha256%s.json"%("_SMOKE" if which=="smoke" else "")))
bad=0
for k,v in man.items():
    p=os.path.join(base,k.replace("/","\\"))
    h=hashlib.sha256()
    with open(p,"rb") as f:
        while True:
            b=f.read(1<<24)
            if not b:break
            h.update(b)
    if h.hexdigest()!=v["sha256"] or os.path.getsize(p)!=v["bytes"]:
        bad+=1;print("MISMATCH",k)
print(which,len(man),"files, bad",bad)
