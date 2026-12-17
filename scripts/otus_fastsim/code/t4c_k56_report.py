
"""T4c: emit report sections 4 (K5) and 5 (K6) from the two verify JSONs (UTF-8)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K5 = json.load(open(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json"), encoding="utf-8"))
K6 = json.load(open(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json"), encoding="utf-8"))
NAME = {"jpsi": "J/ψ", "psi2s": "ψ(2S)", "ups1s": "Υ(1S)"}
SIDE = {"noFSR": "FSR off", "FSR": "FSR on"}
VAR = {"onium_pt": "onium pT", "abs_y": "\\|y\\|(onium)", "mu_pt": "单 μ pT", "abs_mu_eta": "单 μ \\|η\\|"}
out = []
p = out.append

def fmt(x, nd=4):
    return "—" if x is None else f"{x:+.{nd}e}"

p("## 4 K5 与不偏置样本的交叉检查")
p("")
p("### 4.1 对象与方法（数字出处：`verify/T4c/K5_crosscheck.json`）")
p("")
p("偏置加权样本 = `work/priors/biased_v1/<state>_<subset>_biased_v1.npz`（按 `weight` 加权）；不偏置参照：无 FSR 侧取 `dimuon_zprior.npz` 的 `jpsi__/psi2s__/ups1s__` 加 `work/priors/ups1s_v1.npz`（Υ(1S) 合计 357,747 行），带 FSR 侧取 `work/priors/fsr_v1/<state>_fsr_v1.npz`（T4b 产物）。参照侧权重恒为 1。")
p("")
p("- **K5-1 运动学**：onium pT 3–8 GeV 区域内比加权 KS（合并排序 + 归一化累积权重最大差，p 值用 n_eff 渐近近似）；变量为 onium pT、|y|、单 μ pT、单 μ |η|，并给分位对照。参照样本先按 K4 存储筛选（两 μ pT>2.5、|η|<2.5）过滤后再比。")
p("- **K5-2 峰位峰宽**：与第 5 节同一套 smear、分格与两模型拟合；`pull = Δ / 合并误差`，`|pull| < 3` 记为一致。")
p("")
p("### 4.2 运动学（K5-1）")
p("")
p("| 共振 | 侧 | 变量 | D | p | 中位数偏移（偏置−参照）/参照 |")
p("|---|---|---|---|---|---|")
for st, node in K5["kinematics"].items():
    for side, sn in node["sides"].items():
        for var, d in sn["variables"].items():
            ms = d.get("median_shift", {}).get("value")
            p(f"| {NAME[st]} | {SIDE[side]} | {VAR[var]} | {d['D']:.5f} | {d['p_value']:.4f} | {'—' if ms is None else f'{ms:+.4f}'} |")
p("")
p("24 个 KS 的 D 全部 ≤ 0.0245。最大为 ψ(2S)/FSR off/|y|：D = 0.02446、p = 0.0843（n_eff 13,369.9 vs 3,281）；p 最小的是 ψ(2S)/FSR off/单 μ |η|（D = 0.02333、p = 0.0063；24 次检验未做多重性校正）。onium pT 中位数在四个（共振 × 侧）组合内相对一致到 −0.0065～−0.0016。")
p("")
p("### 4.3 峰位峰宽 pull（K5-2）")
p("")
p("| 共振 | 测量条目 | \\|pull\\|≥3 条目 | 最大 \\|pull\\|（格，量） | 自身判读 |")
p("|---|---|---|---|---|")
for st in ("jpsi", "psi2s", "ups1s"):
    s = K5["peaks"][st]["summary"]
    mx = max(s["max_abs_pull_overall"].items(), key=lambda kv: kv[1]["abs"])
    p(f"| {NAME[st]} | {s['n_measured']} | {s['n_abs_pull_ge_3']} | {mx[1]['abs']:.4f}（{mx[1]['cell']}，{mx[0]}） | {'一致' if s.get('consistent') else '不一致'} |")
p("")
p("全体 `|pull|≥3` 共 22 条（J/ψ 16/40、ψ(2S) 6/64、Υ(1S) 0/92）。按量分：modelA_sigma 6、modelB_sigma 6、modelA_mu 5、modelB_mu 5；按侧分 noFSR 13 / FSR 9；按共振分 J/ψ 16 / ψ(2S) 6。最大的是 J/ψ/FSR off/`e1p0`/modelB sigma −5.7036（同格 modelA sigma −5.4575）。三共振 `consistent`：J/ψ false、ψ(2S) false、Υ(1S) true；总判读 `consistent = false`。**没有为取得一致而调整任何偏置参数**（R5）。")
p("")
p("### 4.4 判读")
p("")
p("- 运动学层面，偏置加权样本与不偏置参照在 onium pT 3–8 GeV 内一致（D ≤ 0.0245），偏置与权重未破坏该区域的 pT、|y|、单 μ pT、|η| 分布。")
p("- 峰位/峰宽层面存在系统性不一致，集中在 J/ψ 与 ψ(2S) 的 σ（各 6 条）与 μ（各 5 条），Υ(1S) 全部 < 3。至少两个独立来源能产生这一模式：(i) K5-2 的参照侧未切 K4 存储筛选，population 定义不同（参照侧含任一个 μ pT<2.5 或 |η|>2.5 的事例；若切了，Υ(1S) 的 `p2` 格不可测）；(ii) 加权直方图的有效统计远低于名义行数，而 `pull` 的合并误差用独立样本公式，未含权重抽样带来的额外方差。")
p("- 因此本节的结论只到“在这一口径下不一致”，不构成“偏置设置错误”的证据；也没有据此修改生产设置。")
p("")

p("## 5 K6 逐格 FSR 影响")
p("")
p("### 5.1 与 T4b G4 的差异与相同处（数字出处：`verify/T4c/K6_fsr_impact_per_cell.json`）")
p("")
p("相同：smear 用 `repo/.venv`＋`stub_gauss_io_v1.onnx`（seed 20261106、cut B `pass_dxy_eq_1`）；分格 `abseta = 0.5*(|η1|+|η2|)`、`apt = 0.5*(pt1+pt2)`，`ETA_EDGES=[0,0.6,1.2,1.8,2.4]`、`PT_EDGES=[3.5,5,8,15,40,200]`；两模型 modelA = `t4_anchorfit.fit_hist`（锚点模型）、modelB = 高斯+线性本底；Δ 定义 `Δμ/μ=(μ_FSR−μ_noFSR)/μ_noFSR`、`Δσ/σ` 同构，误差为独立样本 `sqrt(err_FSR²+err_noFSR²)/|x_noFSR|`。")
p("")
p("不同：直方图按 `weight` 加权（误差 `sqrt(Σw²)`，拟合不加权）；拟合门槛从 G4 的 `n_window < 500` 改为 `sum(w) < 500`；成对误差优先用 (chain, seed) 配对批次的逐批拟合散布，但单批每格 `sum(w)` 远小于 500，`fit-level` 成对误差在全部格为 `null`，改在 `cell[\"moments\"]` 给 moment-level（逐批加权 median/σ68 的 Δ_b，`std/√n_b`）；`n_eff ≥ 200` 门槛未放宽。")
p("")
p("K6 输出 20 格（ieta 0–3 × ipt 0–4）。其中 16 格是 K2 锚点格（ipt 1–4，p̄T 5–200 GeV）；ipt=0（3.5–5 GeV）不在锚点表内，只作参考行。")
p("")
p("### 5.2 pooled（三档，A/B 两模型）")
p("")
p("| 共振 | 档 | 对（FSR off / on） | Δμ/μ A | Δμ/μ B | Δσ/σ A | Δσ/σ B |")
p("|---|---|---|---|---|---|---|")
for st in ("jpsi", "psi2s", "ups1s"):
    for t in K6["resonances"][st]["pooled"]:
        dm, ds = t["dmu_over_mu"], t["dsigma_over_sigma"]
        p(f"| {NAME[st]} | {t['tier']} | {t['n_pairs_noFSR']:,} / {t['n_pairs_FSR']:,} | {fmt(dm['modelA']['value'])} ± {dm['modelA']['err_indep']:.2e} | {fmt(dm['modelB']['value'])} ± {dm['modelB']['err_indep']:.2e} | {fmt(ds['modelA']['value'])} ± {ds['modelA']['err_indep']:.2e} | {fmt(ds['modelB']['value'])} ± {ds['modelB']['err_indep']:.2e} |")
p("")
p("### 5.3 逐格 Δ（20 格/共振）")
p("")
for st in ("jpsi", "psi2s", "ups1s"):
    r = K6["resonances"][st]
    p(f"**{NAME[st]}**（FSR off / on 行数 {r['n_events_noFSR']:,} / {r['n_events_FSR']:,}）")
    p("")
    p("| 格 | 状态 | N_eff off/on | Δμ/μ A | Δμ/μ B | Δσ/σ A | Δσ/σ B |")
    p("|---|---|---|---|---|---|---|")
    for c in r["cells"]:
        a, b = c["dmu_over_mu"], c["dsigma_over_sigma"]
        p(f"| {c['label']} | {c['status']} | {c['n_eff_noFSR']:.1f}/{c['n_eff_FSR']:.1f} | {fmt(a['modelA']['value'])} | {fmt(a['modelB']['value'])} | {fmt(b['modelA']['value'])} | {fmt(b['modelB']['value'])} |")
    p("")
    parts = []
    for model in ("modelA", "modelB"):
        vmu = [c["dmu_over_mu"][model]["value"] for c in r["cells"] if c["dmu_over_mu"][model]["value"] is not None]
        vsg = [c["dsigma_over_sigma"][model]["value"] for c in r["cells"] if c["dsigma_over_sigma"][model]["value"] is not None]
        parts.append(f"{model} 的 Δμ/μ {min(vmu):+.4e}～{max(vmu):+.4e}（{len(vmu)} 格）、Δσ/σ {min(vsg):+.4e}～{max(vsg):+.4e}（{len(vsg)} 格）")
    p("范围（有有限 Δ 的格）：" + "；".join(parts) + "。")
    p("")
p("### 5.4 J/ψ 同格比值（分母 = `verify/T4b/lead_anchor_errors.json` 同格系数）")
p("")
p("| 量 | 模型 | 最大比值 | 格 | 该格状态 |")
p("|---|---|---|---|---|")
j = K6["resonances"]["jpsi"]
for field, label in (("ratio_mu", "\\|Δμ/μ\\| ÷ 锚点峰位相对误差"), ("ratio_sigma", "\\|Δσ/σ\\| ÷ 锚点宽度相对误差")):
    for model in ("modelA", "modelB"):
        best = None
        for c in j["cells"]:
            ar = c.get("anchor_ratio") or {}
            if not ar.get("usable"):
                continue
            v = (ar.get(field) or {}).get(model)
            if v is None:
                continue
            if best is None or abs(v) > abs(best[0]):
                best = (v, c["label"], c["status"], c["n_eff_noFSR"])
        if best:
            p(f"| {label} | {model} | {abs(best[0]):.2f} | {best[1]} | {best[2]}（N_eff {best[3]:.0f}） |")
p("")
p("12 个格有可用锚点分母；`e3p4` 因 `anchors_jpsi_v1.csv` 标 `usable=0`（相对宽度误差 <25%、yield >200、峰位在 PDG 3σ 内）被排除，原因写在 JSON 的 `reason`；其余 7 个格锚点可用但 Δ 不可测（`insufficient`），无比值。两个最大值所在格均为 `low_statistics`，只能读作“低统计下 Δ 远大于锚点误差”，不是分辨出的逐格测量。ψ(2S)、Υ(1S) 按任务书只报 Δ、不报比值（`dimuon_anchor` 无 Υ 锚点表，ψ(2S) 锚点表多数格拟合退化）。")
p("")
p("### 5.5 判读限制")
p("")
p("- 逐格统计远低于任务书目标（见 §3.7）：20 格中 J/ψ 只 4 格 ok、ψ(2S) 8 格、Υ(1S) 6 格；ipt=4 列全部 `insufficient`。因此 ipt≥2 与 |η|>1.8 的格里，“逐格 FSR 影响”基本是上限量级的读数，不是测量。")
p("- pooled 三档是同一批样本在不同接受度上的加权结果，不是独立样本；三档之差反映接受度与权重分布的耦合。")
p("- 三共振 pooled 的 Δμ/μ 均为负（FSR 使峰位略低），与 T4b G4 的不偏置结果同号、量级相近（J/ψ −4.68e−4 对 G4 的 −5.5e−4）。")
p("")

path = os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/t4c_report_drafts/report_sec45.md")
open(path, "w", encoding="utf-8", newline="\n").write("\n".join(out))
print("wrote", path, len("\n".join(out)))
