import io
p = "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t2_status.py"
s = io.open(p, encoding="utf-8").read()
old = 'A("合并去重后 **%d** 条被引记录，全部有摘要；其中与 L2 重合 %d 条。'
new = 'A("合并去重后 **%d** 条被引记录，全部有摘要；其中与两轮关键词结果重合 %d 条。'
assert old in s
s = s.replace(old, new).replace("% (len(l3), ms.get(\"l3_merged\", 0)))", "% (L3N, ms.get(\"l3_merged\", 0)))")
io.open(p, "w", encoding="utf-8").write(s)
print("patched")
