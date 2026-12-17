
import io,sys
sys.stdout.reconfigure(encoding="utf-8")
BT=chr(96)
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_STATUS.md"
t=io.open(p,encoding="utf-8").read()
old="| 40,033 字符，十章齐全"
assert t.count(old)==1
t=t.replace(old,"| 40,185 字符，十章齐全")
old2="；K-noMPI 不定义。 |"
assert t.count(old2)==1
t=t.replace(old2,"；K-noMPI 不定义。E 链与 closure 运行所用代码状态与 commit "+BT+"5c20def"+BT+" 一致（核数组适配在运行前完成，提交内容相同）。 |")
io.open(p,"w",encoding="utf-8",newline=chr(10)).write(t)
print("ok",len(t))
# sanity: report has no leftover placeholders, section 7.1 present
r=io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md",encoding="utf-8").read()
print("placeholder count",r.count("[待"))
print("has 7.1", "### 7.1 设置" in r, "| has 7.6", "### 7.6 closure 结论" in r)
print("report chars",len(r))
