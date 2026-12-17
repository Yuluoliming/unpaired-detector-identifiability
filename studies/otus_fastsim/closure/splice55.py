import io
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md"
s=io.open(p,encoding="utf-8").read()
new=io.open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec55.md",encoding="utf-8").read().rstrip()+"\n"
old="### 5.5 新旧对照与 onia 部分\n\n[Z 新旧逐格对照待补；onia 新表依赖 U2/U3 的 α、n，见 5.6]"
assert s.count(old)==1, s.count(old)
s=s.replace(old,new)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print(len(s))
