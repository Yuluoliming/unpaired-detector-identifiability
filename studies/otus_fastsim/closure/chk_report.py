import io,sys
sys.stdout.reconfigure(encoding="utf-8")
txt = io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md", encoding="utf-8").read()
for l in txt.splitlines():
    if l.startswith("## ") or l.startswith("### ") or "[待" in l:
        print(l)
print("bytes", len(txt.encode()))
