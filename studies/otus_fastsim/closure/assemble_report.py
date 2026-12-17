import io
rep = "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md"
txt = io.open(rep, encoding="utf-8").read()
note = open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/probe_sec3.md", encoding="utf-8").read()
b = open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec3b.md", encoding="utf-8").read()
c = open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec3c.md", encoding="utf-8").read()
s41 = open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec41.md", encoding="utf-8").read()
s43 = open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec43a.md", encoding="utf-8").read()
s44 = open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec44.md", encoding="utf-8").read()
new_block = note.rstrip("\n") + "\n\n" + b.strip("\n") + "\n\n" + c.strip("\n") + "\n\n" + s41.strip("\n") + "\n\n" + s43.strip("\n") + "\n\n" + s44.strip("\n") + "\n\n"
i = txt.index("## 3 U2：fsr_v2 生成")
j = txt.index("## 5 U4：锚点拟合修复")
txt2 = txt[:i] + new_block + txt[j:]
io.open(rep, "w", encoding="utf-8").write(txt2)
print("old bytes", len(txt.encode()), "new bytes", len(txt2.encode()))
print("placeholders left:", txt2.count("[待"))
print([l for l in txt2.splitlines() if l.startswith("## ")])
