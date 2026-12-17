import glob,re
for f in glob.glob("docs/*.md")+glob.glob("docs/**/*.md",recursive=True)+glob.glob("results/**/*.json",recursive=True):
    try:t=open(f,encoding="utf-8",errors="ignore").read()
    except:continue
    if "1.9" in t and "3.2" in t:
        for m in re.finditer(r".{80}1\.9.{80}",t):
            s=m.group(0)
            if "3.2" in s: print(f,"|",s.replace("\n"," ")[:220])
