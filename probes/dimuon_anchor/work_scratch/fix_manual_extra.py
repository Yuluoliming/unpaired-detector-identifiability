import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
old = s[s.index("| **额外观测量能换回多少信息** |"):]
old = old[:old.index("\n")]
new = ("| **额外观测量能换回多少信息** | 三种构造全部实测：**原始开角宽度 1.0×**；**解析中位数残差 1.1×**；"
       "**逐事例真值残差 5.5×（不可得）**。原因：固定 (m,pT,y) 时开角因衰变取向散布 **55 mrad**，"
       "而 σ_φ=1e-4 只改变宽度 **0.009 mrad**，相对灵敏度 1.6e-4 对 1% 精度 ⇒ **低 62 倍**。"
       "⇒ **任何由重建对构成的观测量都恢复不了 σ_φ**；需要亚探测器层级信息（径迹段/击中点），那是另一套数据 | "
       "`angle_residual.json`、`observable_gain.json` |")
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL entry corrected to the measured negative result")
