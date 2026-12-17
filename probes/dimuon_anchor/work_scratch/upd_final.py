import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''            "size": "FAILS: trigger acceptance not modelled",''',
              '''            "size": "limited by the efficiency-model precision (KS 0.13-0.34), "
                    "no longer by a missing model",''')
p.write_text(s, encoding="utf-8", newline="\n")

q = pathlib.Path("ENGINEERING_SUMMARY.md")
t = q.read_text(encoding="utf-8")
a = t.index("## 1. 一页结论（Loop 第 2 轮）")
b = t.index("## 2. 系统架构")
new = """## 1. 一页结论（Loop 第 3 轮 · MG5+Pythia 就位）

| # | 目标 | 完成度 | 一句话状态 |
| --- | --- | --- | --- |
| 1 | 学到可靠的探测器响应 | **~78%** | 宽度/标度/先验保真/Z 谱闭合/**触发效率**全部有数字；尾部与核心宽度不可分离 |
| 2 | 回答"需要多少信息" | **~85%** | 曲线已交付；真实数据版不可用作标度律 |
| 3 | 验证过的快模拟器 | **~84%** | 29/36 + encoder 3/3 + 往返 3/3 + 先验版 28/36 |
| 4 | 可复现论文成果 | **~82%** | 7 页 PDF（含 MG5+Pythia 章节）、预算 9/11 已测、样式规范 |

### MG5 + Pythia 环境（本轮建成）

| 项 | 数字 |
| --- | --- |
| Madgraph5_aMC@NLO | 3.5.8，GitHub 镜像安装（launchpad 全 404） |
| `p p > z > mu+mu-` | σ = **1362 ± 0.5 pb**，10⁵ 事例 |
| Pythia8 读 LHE 簇射 | **90,078** 个 μμ 对 |
| 夸克偶素 `Onia:all(3S1)` | J/ψ **0.8465/事例** vs minimum-bias 0.0014 → **628 倍** |
| z-space 先验总计 | **603,520 对**，逐源质量峰全部过验证 |
| 触发效率 | 可测：KS(y) **0.13–0.34**（独立观测量） |

### 先验作为 z-space 训练数据

| 真值来源 | 合计 | J/ψ | ψ(2S) | Υ(1S) |
| --- | --- | --- | --- | --- |
| 观测数据（交付版） | **29/36** | 13/16, 1.023 | 9/10, 1.009 | 7/10, 1.004 |
| 生成器先验（未重加权） | 1/36 | 0/16, 1.631 | 0/10, 2.520 | 1/10, 0.964 |
| **生成器先验 + 接受度重加权** | **28/36** | 13/16, 0.987 | 9/10, 0.984 | 6/10, 0.910 |

### 独立物理验证

MG5+Pythia 的**真值层** Z 峰中位 **90.79 GeV**，数据峰 **90.81 GeV**，差 **0.02%** ——
Z 的 −0.42% 是 QED FSR 线形伪移，不是探测器标度偏差，**不依赖任何探测器假设**。

### 仍未完成

- 夸克偶素的 MG5 矩阵元需要 NRQCD UFO / HELAC-Onia（当前走 Pythia 专用产生）
- 数据/代码发布、作者信息、Extended Data
- 尾部形状与核心宽度不可分离（重训反事实已证明）

"""
t = t[:a] + new + t[b:]
q.write_text(t, encoding="utf-8", newline="\n")
print("summary updated")
