import pathlib
d = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ml/03_goal_reassessment.md")
t = d.read_text(encoding="utf-8")
t = t.replace("# 7. Z 区决定性实验：**最便宜的版本失败了 66%**",
              "# 7. Z 区决定性实验【已被第 8 节作废，保留作为撤回记录】")
t = t.replace("| 最便宜的实现行不行？ | **不行**，Z 区就差 66%，且原因还分不清 |",
              "| 最便宜的实现行不行？ | **见第 8 节：此结论作废**。修正参照后两者差 9%，先验模型拟合更好 |")
d.write_text(t, encoding="utf-8", newline="\n")
print("section 7 marked as retracted")
