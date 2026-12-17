
import io,sys
sys.stdout.reconfigure(encoding="utf-8")
BT=chr(96)
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_REPORT.md"
t=io.open(p,encoding="utf-8").read()
old="全部收敛；稳定性（两端各收窄 10%，74–106 GeV）结果在 "+BT+"…→ cells.<label>.narrow"+BT+"。"
assert t.count(old)==1
new=(old+"撞边界检查（"+BT+"→ cells.<label>.nominal.at_bound"+BT+"）：3 个格（e1_p4、e2_p4、e3_p4）的指数本底衰减长度撞上界（L=400 GeV，即窗宽的 10 倍，窗内背景近似常数、变化约 10%），其余 5 格无参数撞界；这 3 格的峰位与宽度因此更依赖背景形式（5.4 末段诊断）。")
t=t.replace(old,new)
io.open(p,"w",encoding="utf-8",newline=chr(10)).write(t)
print("len",len(t))
