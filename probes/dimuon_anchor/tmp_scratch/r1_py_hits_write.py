import os, re
root = r"C:\Users\AhrixMarin\Desktop\otus_rebirth"
roots = ["code", "tools", "tmp"]
pat = re.compile(r"otus_rebirth|AhrixMarin|C:\\\\|C:/|/home/|/sessions/|Desktop")
rows=[]
for base in roots:
    p = os.path.join(root, base)
    if not os.path.isdir(p): continue
    for dp,dn,fn in os.walk(p):
        for f in fn:
            if not f.endswith(".py"): continue
            fp=os.path.join(dp,f)
            try: lines=open(fp,encoding="utf-8",errors="ignore").read().splitlines()
            except OSError: continue
            for i,l in enumerate(lines,1):
                if pat.search(l):
                    rows.append(f"{os.path.relpath(fp,root)}:{i}\t{l.strip()}")
open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/r1_py_hits.txt","w",encoding="utf-8").write(f"HITS {len(rows)}\n"+"\n".join(rows))
print("HITS",len(rows))
