import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = "**这两条把论文的中心从\"模型\"移到\"测量设计\"**"
add = """| **closure 仪器的自我标定** | 固定同一个响应、只换真值集合：宽度比中位 **1.028**，范围 0.974–**1.638**；**5 格中有 2 格仅因集合差异就超出 10% 带**；集合差异解释了 22/36 vs 20/36 之差的 **42%**。⇒ **这类 closure 本身是 ~3%（中位）、最高 60%（单格）的仪器**，分不开"响应误差"与"集合失配" | `ensemble_bias.json` |
| **先验覆盖不足的量化** | 20 个 J/ψ 格中，先验经 pT 重加权后**只有 5 格**有足够事例可比 —— 生成器先验不是数据运动学的替代品 | 同上 |

**这三条把论文的中心从"模型"移到"测量设计"**"""
assert old in s
s = s.replace(old, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL updated with the instrument calibration")
