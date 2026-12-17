import io
p="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec75.md"
s=io.open(p,encoding="utf-8").read()
s=s.replace("### 7.4 D20","### 7.5 D20",1)
s=s.replace("\u89c1 7.4","\u89c1 7.3",1) if False else s
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print(s.split("\n")[0])
