import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = "**这两条把论文的中心从\"模型\"移到\"测量设计\"**"
add = """| **实测误差下的标度律** | 逐格实测误差（中位 **0.43%**，范围 0.17–3.64%）替代 1% 假设后：地板 **2.10×10⁻⁴**，条件数 **96→248**（前向格误差大，恶化条件）；8 格到 1e-3、9 格到 5e-4 | `anchor_scaling.json` |
| **η 斜率的实测（推翻旧解释）** | 数据重建真值 **+0.065±0.022（+3.0σ）**，生成器真值 **−0.056±0.020（−2.8σ）**，**两者差 4.1σ、符号相反**。⇒ 若残差是响应的固定性质，两个真值集合采样同一网格必有同号斜率。**所以"残差在 η 斜率"这一读数被实测否决**；closure 测的是"响应 ∘ 特定真值集合"，不是响应本身 | `eta_slope.json` |

**这两条把论文的中心从"模型"移到"测量设计"**"""
assert old in s
s = s.replace(old, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL updated with the measured scaling and the eta-slope reversal")
