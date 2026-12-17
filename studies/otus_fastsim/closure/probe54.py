import io,sys
sys.stdout.reconfigure(encoding="utf-8")
t=io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md",encoding="utf-8").read()
for kw in ["400 GeV","撞上界","撞下界","at_bound","上界"]:
    idx=[i for i in range(len(t)) if t.startswith(kw,i)]
    print(kw, len(idx))
i=t.find("### 5.4 数据新表"); print(t[i:i+2200])
