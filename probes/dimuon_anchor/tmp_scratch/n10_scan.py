import glob,re
pats=["3e-10","3e-10","10^{-10}","0.8\\%","0.8 %","0.42","90.79","90.81","0.57","1.9--3.2","1.9-3.2","gain"]
for f in glob.glob("docs/**/*.md",recursive=True)+glob.glob("deliverables/*.md")+glob.glob("paper/*.tex"):
    try:t=open(f,encoding="utf-8",errors="ignore").read()
    except:continue
    hits=[]
    for p in ["3e-10","10^{-10}","90.79","90.81","0.57","1.9--3.2"]:
        if p in t: hits.append(p)
    if hits: print(f,hits)
