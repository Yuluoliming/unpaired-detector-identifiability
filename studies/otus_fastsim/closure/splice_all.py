import io,sys,re
sys.stdout.reconfigure(encoding="utf-8")
def rd(p): return io.open(p,encoding="utf-8").read()
def strip_heading(t):
    lines=t.split(chr(10))
    assert lines[0].startswith("## "), lines[0]
    return chr(10).join(lines[2:]).strip()+chr(10)
rep=rd("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md")
# 0
assert rep.count("[待 U6/U7 完成后填写]")==1
rep=rep.replace("[待 U6/U7 完成后填写]", strip_heading(rd("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec0.md")).strip())
# 7
ph7="[待 E 链运行后填写：C-Z、C-onia、E-bkg、N_os 变化、系统误差、显著标记]"
assert rep.count(ph7)==1
body7=chr(10).join(strip_heading(rd("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec71.md")).strip().split(chr(10))[1:]).strip()
for f in ("sec72.md","sec73.md","sec74.md","sec75.md","sec76.md"):
    body7 += chr(10)+chr(10)+rd("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/"+f).strip()
rep=rep.replace(ph7, body7.strip())
# 9
m=re.search(r"## 9 未解决问题与需人工决定\n\n(.*?)\n\n## 10 ", rep, re.S)
assert m
rep=rep[:m.start(1)]+strip_heading(rd("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec9.md")).strip()+rep[m.end(1):]
# 10
ph10="[待全部完成后汇总]"
assert rep.count(ph10)==1
rep=rep.replace(ph10, strip_heading(rd("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec10.md")).strip())
io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md","w",encoding="utf-8",newline=chr(10)).write(rep)
print("len",len(rep))
print("remaining placeholders:", rep.count("[待"))
for line in rep.split(chr(10)):
    if line.startswith("#"): print(line)
