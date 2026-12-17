import os, re
root = r"C:\Users\AhrixMarin\Desktop\otus_rebirth"
pat = re.compile(r"otus_rebirth|AhrixMarin|C:\\\\|C:/|/home/|/sessions/|Desktop")
for base in ["code","tools","paper"]:
    p=os.path.join(root,base)
    if not os.path.isdir(p): 
        print("MISSING",base); continue
    rows=[]
    for dp,dn,fn in os.walk(p):
        for f in fn:
            ext=os.path.splitext(f)[1].lower()
            if ext not in (".py",".md",".tex",".json",".yaml",".yml",".txt",".csv",".sh"): continue
            fp=os.path.join(dp,f)
            try: lines=open(fp,encoding="utf-8",errors="ignore").read().splitlines()
            except OSError: continue
            for i,l in enumerate(lines,1):
                if pat.search(l): rows.append(f"{os.path.relpath(fp,root)}:{i}\t{l.strip()}")
    open(f"tmp/r1_{base}_hits.txt","w",encoding="utf-8").write(f"HITS {len(rows)}\n"+"\n".join(rows))
    print(base,len(rows))
