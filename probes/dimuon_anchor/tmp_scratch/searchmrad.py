import glob
for f in glob.glob("results/**/*.json",recursive=True):
    try:t=open(f,encoding="utf-8",errors="ignore").read()
    except:continue
    if "mrad" in t and ("55" in t or "0.009" in t): print(f)
