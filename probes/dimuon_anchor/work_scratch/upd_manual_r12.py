import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = "**这三条把论文的中心从\"模型\"移到\"测量设计\"**"
add = """| **额外观测量能换回多少信息** | 实验室开角：**原始逐格宽度**加进去改进 **1.0 倍**（事件间散布 29.7 mrad vs 涂抹贡献 0.006 mrad，被淹没 3 个量级）；**相对无涂抹真值的残差**改进 **5.5 倍**（残差宽度 0.1 mrad）。5.5 是**上界**——残差需逐事例真值。实际观测量应拟合开角**分布形状**，信息量介于两者之间 | `observable_gain.json` |

**这一条回答了评审提出的问题里最实用的那一半："还需要哪些额外观测"** —— 答案是**开角可观测量**，且**不需要新数据**（缪子方向已在开放数据里），缺的是二体衰变开角分布的前向模型。

**这四条把论文的中心从"模型"移到"测量设计"**"""
assert old in s
s = s.replace(old, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL updated with the observable-gain result")
