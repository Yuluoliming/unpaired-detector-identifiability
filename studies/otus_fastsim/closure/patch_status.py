
import io,sys
sys.stdout.reconfigure(encoding="utf-8")
BT=chr(96)
def b(s): return s.replace("@",BT)
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_STATUS.md"
t=io.open(p,encoding="utf-8").read()
lines=t.split(chr(10))
def replace_row(prefix,new):
    idx=[i for i,l in enumerate(lines) if l.startswith(prefix)]
    assert len(idx)==1, (prefix,len(idx))
    lines[idx[0]]=new
u6=b("| U6 closure（C-Z、C-onia、E-bkg） | DONE（C-Z 全部；C-onia 仅 Υ(1S)；E-bkg 仅 Υ(1S)；J/ψ、ψ(2S) 因 α、n BLOCKED） | "
"伪数据：@work/closure/cz_pseudo_val.npz@ 488,819 对（911,172 val 事例中 489,355 有两好 μ）、@conia_pseudo_ups1s.npz@ 59,115 对（81,172 中，接受率 0.7283）。"
"链模块 @repo/src/otus_fastsim/closure/{chains,embedchain,compare}.py@ + 12 项单测。**C-Z 名义**（@verify/T8a/U6_closure_z_nominal.json@）：merged μ 90.8736→90.8294 GeV（rel −0.0487%）、σ 1.3005→1.4041 GeV（rel +7.9675%）；bootstrap 100（seed 20271501）：−0.0484±0.0077%（−0.0536…−0.0426）、+7.92±1.70%（+7.74…+8.92）⇒ **峰位不标记、宽度标记「嵌入法偏差显著」**（8 格 rel_σ 全为正）。"
"无 FSR 对照（@U6_closure_z_nofsr.json@）：+0.2440%/−6.5191% ⇒ FSR 使宽度移动 +14.5 pp。**C-onia Υ(1S)**：跨 12 格 joint 合并不可用（阻塞记录第 4 条），改报逐格逆方差加权聚合 10 格（@U6_closure_ups1s_aggregate.json@）：rel_μ=−0.0181%（bootstrap 68% −0.0267…−0.0157）、rel_σ=−0.81%（−1.70…+0.42）⇒ 均不触发标记。**E-bkg**（@U6_closure_ups1s_ebkgboot.json@，注入 255,045 对、合并链 Σw=6,924.45）：rel_μ=−0.0139%（boot −0.0187…−0.0111）、rel_σ=+1.06%（boot 均值 +1.66%，+1.18…+2.03）。"
"**N_os**：Z 的 10/100 份与名义差 ≤0.0013 pp（μ）/≤0.30 pp（σ），小于 bootstrap 半宽 ⇒ 50 足够；Υ 宽度 10 份 −6.99%、100 份 +1.65%（30 次 bootstrap ±1.01，+1.56…+3.60）⇒ 50 是下限但不证明收敛，计入方法不确定度。"
"**D20 第 1–3 项**：Z 第 1 项结构性 0（单档核，single 与 nominal 逐元素相同）、第 2 项 −0.0487%/+7.9675%、第 3 项 +0.0017/−0.553 pp；Υ 第 1 项 +0.008/+0.35 pp、第 2 项 −0.0181%/−0.81%、第 3 项 −0.0003/−0.092 pp；K-noMPI 不定义。 |")
replace_row("| U6 closure", u6)
u8=b("| U8 报告 @docs/T8a_REPORT.md@ | DONE | 40,033 字符，十章齐全：§0 摘要（完成度、逐项数字与资源）、§1 U0、§2 U1、§3 U2、§4 U3、§5 U4（5.1–5.6）、§6 U5（BLOCKED）、§7 U6（7.1–7.6）、§8 U7（BLOCKED）、§9 未解决问题与需人工决定（7 条）、§10 文件引用（保留/可删，按目录分表）。所有数字带「文件 → 字段路径」。 |")
replace_row("| U8 报告", u8)
t=chr(10).join(lines)
a=t.find("## 资源与并发（R12 / R6）"); z=t.find("## 环境（U0 记录")
assert a>0 and z>a
new_res=b("## 资源与并发（R12 / R6）")+chr(10)+chr(10)+b(
"- 已用墙钟合计约 3.2 h（上限 36 h）：U0 < 10 min；U4.1 21.6 s；U4.2 直方图 27.2 s + Z 拟合约 2 min；U4.3 各约 40 s；U2 生成 4,767 s = 1.324 h（上限 6 h，峰值 11 进程 ≤12）；U3 核与诊断 61 s；U6 名义 E 链 66 s（Z）+ 6 s（Υ），变体与 bootstrap 合计约 1 h；报告拼装 < 1 min。")+chr(10)+b(
"- 新增磁盘约 8.4 GB（上限 30 GB）：@work/priors/fsr_v2@ 1,854 MiB（含核 85.9 MB）、@work/closure@ 2,349 MiB、@work/u2_tmp/raw@ 1,650 MiB（可删）、@verify/T8a@ JSON 6.72 MB、@work/anchors@ 0.24 MB。未删除任何文件。")+chr(10)+b(
"- R6：每个生成/大计算步骤前读 @docs/T7b_STATUS.md@；T7b 第二段 S8 写模型代码、S7b 等空机，无测速进程，未触发等待；U2 生产期间与 T7b 共用机器，并发保持 ≤11。")+chr(10)+b(
"- 占位冒烟产物仍在 @work/anchors/smoke/@（占位 α=1.5、n=5），不得引用为结果；@verify/T8a@ 与 @work/closure@ 下的 smoke 类文件在报告 §10 标为可删。")+chr(10)+chr(10)
t=t[:a]+new_res+t[z:]
anchor="## 资源与并发（R12 / R6）"
add=(b("6. **Υ 宽度闭合的误差包络（需裁决）**：N_os 10→100 使 Υ 宽度移动约 2.5 个百分点、E-bkg 注入使其移动 +1.9 个百分点，两者都大于 bootstrap 68% 半宽（0.97 个百分点）。是否把该包络作为 T8b 的 Υ 宽度系统误差项写入。")+chr(10)+
     b("7. **C-Z 宽度 +7.97% 的解释是否需独立验证**：报告 §7.6 判为「伪数据 reco 再重建导致分辨率重复计入」的推断（无独立链验证）。是否在 T8b 用 gen 级伪数据跑同一 E 链做交叉验证。")+chr(10)+
     b("8. **U1 的 bootstrap 是否补跑**：200 次在 76/79 格完成时按墙钟硬上限中止（余 3 个低权重格单格 20+ min），该字段只作定性参考；补跑约 20 min。")+chr(10)+chr(10))
i=t.find(anchor)
t=t[:i]+add+t[i:]
io.open(p,"w",encoding="utf-8",newline=chr(10)).write(t)
print("len",len(t))
