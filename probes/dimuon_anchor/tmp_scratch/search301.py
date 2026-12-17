import glob,re
for f in glob.glob("results/**/*.json",recursive=True):
    try:t=open(f,encoding="utf-8",errors="ignore").read()
    except:continue
    if "3.01" in t:
        for m in re.finditer(r".{100}3\.01.{100}",t):
            s=m.group(0)
            if "10.0" in s or "1.0" in s: print(f,"|",s[:260])
