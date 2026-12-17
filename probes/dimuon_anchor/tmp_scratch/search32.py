import glob
for f in glob.glob("docs/*.md")+glob.glob("results/**/*.json",recursive=True)+glob.glob("code/**/*.py",recursive=True):
    try:t=open(f,encoding="utf-8",errors="ignore").read()
    except:continue
    for i,l in enumerate(t.split("\n"),1):
        if "3.2" in l and ("1.9" in l or "9--3" in l or "9-3" in l):
            print(f,i,l.encode("unicode_escape").decode()[:400])
