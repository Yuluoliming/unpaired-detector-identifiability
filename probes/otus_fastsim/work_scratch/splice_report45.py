
import io, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rp = os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4c_REPORT.md")
lines = open(rp, encoding="utf-8").read().split("\n")
i4 = next(i for i, l in enumerate(lines) if l.startswith("## 4 K5"))
i6 = next(i for i, l in enumerate(lines) if l.startswith("## 6 K7"))
sec45 = open(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/t4c_report_drafts/report_sec45.md"), encoding="utf-8").read().rstrip("\n").split("\n")
head, tail = lines[:i4], lines[i6:]

sec8 = """## 8 未解决问题

1. **每格 N_eff 未达 1e4**：96 个（共振 × 套 × 格）中 0 个达标（§3.3、§3.7）。最好的是 Υ(1S) 的 5–8 与 8–15 GeV 列（10²–10³），最差的是 J/ψ 的 40–200 GeV 列（1.9–8.5）。在 7 h 生产预算内，按当前偏置机制（@@BT@@PhaseSpace:bias2Selection@@BT@@ 偏置的是硬过程 pTHat，不是 onia 的 p̄T）无法补齐；要达标需更强偏置、更多 CPU 时间，或换偏置变量（Pythia 8.318 内置只提供 pTHat 偏置）。
2. **ipt=4 行（p̄T 40–200 GeV）在全部六个数据集里只有 3–11 对**（§3.2），K6 全标 @@BT@@insufficient@@BT@@。该行是否并入 ipt=3、或直接声明不可测，未定。
3. **链提前终止（SIGTERM）来源未查明**（§3.6）：@@BT@@443_fsr@@BT@@ 的 chain 2 停在 04:06:52Z（2 批）、chain 4 停在 07:00:41Z（22 批）、chain 0 停在 10:44:36Z（33 批），@@BT@@rc=143@@BT@@；生产期内 WSL 未重启、无 OOM 记录。后果是 fsr 侧批数少于 nofsr 侧，成对比较只能按 (chain, seed) 交集配对。
4. **K5 的 22 条 @@BT@@|pull|≥3@@BT@@ 未追到根因**：候选解释是参照侧未切 K4 存储筛选（population 差异）与加权方差未进误差分母；两者都未做定量裁决（例如参照侧加同筛选后重跑，或把权重方差并入 pull 分母）。
5. **K6 的 fit-level 成对误差全为 @@BT@@null@@BT@@**：单批每格 @@BT@@sum(w)@@BT@@ 远小于 500，只能用 moment-level（逐批加权 median/σ68 的散布）。峰位与宽度的成对误差因此不是拟合误差。
6. **加权直方图与不加权拟合的组合未经闭检**：直方图按 Σw 填充、误差 sqrt(Σw²)，但拟合目标函数不加权；在权重离散大（w_max 4–10）的格里，这一近似的偏差量级未估计。
7. **锚点误差分母覆盖不全**：J/ψ 只有 12/20 格可算比值（@@BT@@e3p4@@BT@@ unusable、7 格 Δ 不可测）；ψ(2S) 锚点表多数格拟合退化；@@BT@@dimuon_anchor@@BT@@ 无 Υ 锚点表，Υ(1S) 的比值按任务书不报。
8. **K5 的 KS p 值未做多重性校正**：24 次检验中最小 p = 0.0063（ψ(2S)/FSR off/单 μ |η|），Bonferroni 校正后不显著。@@BT@@verdict.consistent=false@@BT@@ 由 pull 判据给出，不由 KS 给出。
9. **K3 规则的字面结果不可用**（§2.4）：字面胜出者（Υ(1S) 的 pow3_ref6）的 16 格最小 N_eff 全靠 <20 事例的 40–200 GeV 格取得，实施时按文档化的两处偏离选了 pow2_ref4。该偏离是否被接受未定。
10. **K5-2 的参照 population 与 K4 产品不同**：参照侧未切存储筛选，属 documented 差异；若按同筛选重跑，Υ(1S) 的 8–15 GeV 格样本会不足。这是口径选择问题，需在下一轮统一定义。

### 需要人工决定

- 是否接受 0/96 格达标的结果，用现有 N_eff（及 @@BT@@insufficient@@BT@@ 格的上限量级）进入 P3 正向折叠。
- 是否为 ipt=4（p̄T 40–200 GeV）单独设计更强偏置，或放弃该行。
- 是否按第 4 条的候选解释做一次 K5 定量复核（参照侧加存储筛选、权重方差并入误差）后重跑。
- 是否为 K6 补一次"按批拟合"的生产（需把每批事例数提高到每格 @@BT@@sum(w) ≥ 500@@BT@@）。
"""
_sec8_nl = chr(96).join(sec8.split("@@BT@@")).split("\n")

out = head + sec45 + [""] + tail
j8 = next(i for i, l in enumerate(out) if l.startswith("## 8 未解决问题"))
out = out[:j8] + _sec8_nl
open(rp, "w", encoding="utf-8", newline="\n").write("\n".join(out).rstrip("\n") + "\n")
print("lines", len(out), "bytes", os.path.getsize(rp))
print("i4", i4, "i6", i6)
