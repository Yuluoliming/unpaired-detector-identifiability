import io,sys
sys.stdout.reconfigure(encoding="utf-8")
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md"
t=io.open(p,encoding="utf-8").read()
old="## 7 U6：closure"+chr(10)+chr(10)+"**伪数据（真实世界）**"
assert t.count(old)==1
new="## 7 U6：closure"+chr(10)+chr(10)+"### 7.1 设置"+chr(10)+chr(10)+"**伪数据（真实世界）**"
t=t.replace(old,new)
io.open(p,"w",encoding="utf-8",newline=chr(10)).write(t)
print("len",len(t))
i=t.find("## 0 结论摘要"); print(t[i:i+1200])
