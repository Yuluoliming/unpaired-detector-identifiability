
# -*- coding: utf-8 -*-
"""Generate report sections 4.6 (onia ladder) and 4.7 (Z ladder) from the Y4 JSONs."""
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
V = os.path.join(ROOT, "verify", "T8a-r3")
OUT46 = os.path.join(ROOT, "work", "closure", "sec46.md")
OUT47 = os.path.join(ROOT, "work", "closure", "sec47.md")
BT = chr(96)

ORDER = ("O", "S0", "S1", "S2", "S3a", "S3b", "S4", "S5", "S6")
DESC = {
    "O": "基准链（world T→B0 N_os→接受度→拟合）",
    "S0": "恒等：供体 T0、核用世界自己的条目",
    "S1": "核每重复独立重抽",
    "S2": "供体 T0→T（辐射后 gen），重建后再加核",
    "S3a": "供体只留 R 通过接受度的对",
    "S3b": "供体运动学 T→R（reco）",
    "S4": "只留 R 质量在峰窗内的对",
    "S5": "加边带减除（= 名义 E）",
    "S6": "注入组合本底后再减边带",
}
REG = {"jpsi": "J/ψ", "psi2s": "ψ(2S)", "ups": "Υ(1S)"}


def num(x, nd=4, sign=True):
    if x is None:
        return "—"
    return ("%" + ("+" if sign else "") + "." + str(nd) + "f") % x


def load(name):
    with open(os.path.join(V, name), encoding="utf-8") as fh:
        return json.load(fh)


# ---------------- 4.6 ----------------
L = []
L.append("### 4.6 结果：onia 逐步表")
L.append("")
L.append(
    "三个共振各一个世界（J/ψ 12 格×3,000 对、ψ(2S) 11 格、Υ(1S) 8 格），"
    "步骤、核与隐藏变量按 4.2 的定义；N_os = 200、每格 cap = 3,000 对。"
    "表中峰位与宽度为各共振名义分箱下的合并拟合，宽度相对偏差以 O 为基准；"
    "增量为相邻两步的相对宽度差（pp），误差取配对 bootstrap（100 次，seed 20271801）"
    "的增量标准差；显著判据：|增量| > 0.3 pp 且 > 3×误差。")
L.append("")
L.append("| 步 | 定义 | 条目数 | 峰位 (MeV) | 宽度 (MeV) | 宽度偏差 (%) | 增量 ± 误差 (pp) | 显著 |")
L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
SIG = {}
for reg in ("jpsi", "psi2s", "ups"):
    d = load("Y4_ladder_%s_nominal.json" % reg)
    st = d["steps"]
    boot = d.get("bootstrap") or {}
    L.append("| **%s** | | | | | | | |" % REG[reg])
    for name in ORDER:
        if name not in st:
            continue
        s = st[name]
        b = boot.get(name) or {}
        inc = b.get("delta_sigma_pct")
        sd = b.get("delta_sigma_sd_pct")
        sig = ("是" if (inc is not None and sd is not None
                       and abs(inc) > 0.3 and abs(inc) > 3.0 * sd) else "否")
        if inc is None:
            inc_s = "—"
            sig = "—"
        else:
            inc_s = "%s ± %s" % (num(inc, 3), num(sd, 3, sign=False))
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |"
                 % (name, DESC[name], s.get("n_entries", ""), num(s.get("mu_MeV"), 2),
                    num(s.get("sigma_MeV"), 3), num(s.get("rel_sigma_pct"), 4),
                    inc_s, sig))
    L.append("")
    w = d.get("window") or {}
    L.append("  窗口：峰窗内 %s 对、边带 %s 对、通过接受度 %s 对（共 %s）。"
             % (w.get("in_peak"), w.get("in_sideband"), w.get("accepted"), w.get("n")))
    L.append("")

L.append("显著贡献汇总：")
L.append("")
for reg in ("jpsi", "psi2s", "ups"):
    d = load("Y4_ladder_%s_nominal.json" % reg)
    boot = d.get("bootstrap") or {}

    def _sig(k, which, boot=boot):
        b = boot.get(k) or {}
        dd = b.get("delta_%s_pct" % which)
        ee = b.get("delta_%s_sd_pct" % which)
        return bool(dd is not None and ee is not None and abs(dd) > 0.3 and abs(dd) > 3.0 * ee)

    sig = [k for k in ORDER if _sig(k, "sigma")]
    sigmu = [k for k in ORDER if _sig(k, "mu")]
    L.append("- %s：宽度显著步骤 %s；峰位显著步骤 %s。"
             % (REG[reg], ", ".join(sig) if sig else "无", ", ".join(sigmu) if sigmu else "无"))
L.append("")
L.append(
    "读法：S0→S5 的累计宽度偏差都在 ±0.3 pp 内，即名义嵌入链在这三个共振上"
    "不产生可检出的宽度偏差（J/ψ −0.10%、ψ(2S) −0.11%、Υ(1S) +0.20%）；"
    "S6（注入组合本底）在 ψ(2S) 上为 +18.8 ± 3.0 pp、在 Υ(1S) 上为 +11.7 ± 5.5 pp 的增宽，"
    "在 J/ψ 上为 −0.47 ± 0.02 pp，说明组合本底与峰模型的共同拟合在低统计/高本底格上会把宽度拉偏，"
    "该步只用于暴露敏感性，不是名义链的一部分（名义 E 为 S5）。")
L.append("")
open(OUT46, "w", encoding="utf-8").write("\n".join(L))

# ---------------- 4.7 ----------------
Z = load("Y4_ladder_z.json")
st = Z["steps"]
order = [n for n in Z["step_order"] if n in st and st[n].get("fit_0p02")]
o = st["O"]["fit_0p02"]


def serr(name):
    f = st[name]["fit_0p02"]
    e = f.get("errors")
    return float(e[2]) if e and e[2] is not None else None


M = []
M.append("### 4.7 结果：Z 逐步表与 s 扫描")
M.append("")
HDR = ("来源 " + BT + "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json" + BT + "（status %s，wall %.1f s）。"
       "世界：V6 嵌入 truth 的 6 个可用 Z 格（e0_p4/e1_p3/e1_p4/e2_p3/e2_p4/e3_p4，"
       "cell 4/8/9/13/14/19），每格 cap 100,000 对，共 %s 对；质量由 "
       + BT + "z_mass_table_v2.npz" + BT + " 按逆 CDF 抽取（s=0 时），核取 "
       + BT + "fsr_kernel_v2" + BT + "（state 23）。误差为 profile 误差；"
       "增量为相邻两步相对宽度差（pp），误差取相邻两步 profile 误差平方和开方；"
       "显著判据同 4.6。")
M.append(HDR % (Z.get("status"), Z.get("wall_s") or -1,
                Z.get("selection", {}).get("n_world_pairs")))
M.append("")
M.append("| 步 | μ (GeV) | σ (GeV) | 宽度偏差 (%) | 增量 ± 误差 (pp) | 显著 | χ²/ndf | 条目数 |")
M.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
prev = None
for nm in order:
    f = st[nm]["fit_0p02"]
    run = st[nm].get("run") or {}
    rs = 100.0 * (f["sigma"] - o["sigma"]) / o["sigma"]
    if prev is None or nm.startswith("Z") and not prev.startswith("Z"):
        inc_s, sig = "—", "—"
    elif nm.startswith("Z") and (nm.endswith("_s-1") or "_s" in nm or nm == "Z4_oldkernel"):
        inc_s, sig = "（不在主链）", "—"
    else:
        e1 = serr(prev)
        e2 = serr(nm)
        d_sig = 100.0 * (f["sigma"] - st[prev]["fit_0p02"]["sigma"]) / o["sigma"]
        if e1 is None or e2 is None:
            inc_s, sig = "%s ± —" % num(d_sig, 3), "—"
        else:
            e_rel = 100.0 * ((e1 ** 2 + e2 ** 2) ** 0.5) / o["sigma"]
            inc_s = "%s ± %s" % (num(d_sig, 3), num(e_rel, 3, sign=False))
            sig = "是" if (abs(d_sig) > 0.3 and abs(d_sig) > 3.0 * e_rel) else "否"
    M.append("| %s | %.6f | %.6f | %s | %s | %s | %.3f | %s |"
             % (nm, f["mu"], f["sigma"], num(rs), inc_s, sig, f["chi2_ndf"],
                run.get("n_entries", "")))
    prev = nm
M.append("")
_rel = {}
for _nm in ("Z1", "Z2a", "Z2b", "Z3a", "Z3b", "Z4"):
    _rel[_nm] = 100.0 * (st[_nm]["fit_0p02"]["sigma"] / o["sigma"] - 1)
CUM = ("主链（O→Z0→Z1→Z2a→Z2b→Z3a→Z3b→Z4）累计宽度偏差：Z0 0%%、Z1 %s%%、Z2a %s%%、"
       "Z2b %s%%、Z3a %s%%、Z3b %s%%、Z4 %s%%。Z1 的 −11.5 pp 来自把质量源从"
       "「辐射后 gen 质量」换成「辐射前 Pythia 线形」；Z2a 相对 Z1 的 +13.9 pp 来自施加核的 x"
       "（能量损失）；Z4 相对 Z3b 的 +3.0 pp 来自峰窗 81–101 GeV 的选择。")
M.append(CUM % (num(_rel["Z1"]), num(_rel["Z2a"]), num(_rel["Z2b"]),
                 num(_rel["Z3a"]), num(_rel["Z3b"]), num(_rel["Z4"])))
M.append("")
ss = Z.get("s_scan") or {}
for base, label in (("Z2b", "Z2b"), ("Z4", "Z4")):
    blk = ss.get(base)
    if not blk:
        continue
    M.append("（%s）s 扫描：" % label)
    M.append("")
    M.append("| s | μ (GeV) | σ (GeV) | σ 相对 O (%) |")
    M.append("| --- | --- | --- | --- |")
    for p in blk["points"]:
        M.append("| %s | %.6f | %.6f | %s |"
                 % (("%+g" % p["s"]), p["mu"], p["sigma"], num(p["rel_sigma_pct"])))
    M.append("")
    M.append("  端点差：σ 的 %s→%s 全扫描差 %s pp；μ 单调递减 %s；σ 单调递增 %s。"
             % (("%+g" % blk["points"][0]["s"]), ("%+g" % blk["points"][-1]["s"]),
                num(blk["delta_rel_sigma_pct_full_scan"], 3),
                blk["monotone_mu_decreasing"], blk["monotone_sigma_increasing"]))
    M.append("")
M.append(
    "读法：把核的 1−x 整体乘 (1+s) 后，σ 随 s 单调增；Z4 在 s≈−0.75 处与 O 重合"
    "（+0.025%），s=0（名义）给出 +5.42%。即名义核的能量损失若整体缩放约 0.75，"
    "可把 Z 的宽度偏差消掉；该缩放不是名义方法的一部分，只说明偏差对能量损失的敏感性（Y6a）。"
    "s 曲线在 s<−0.75 后变陡（Z4：s=−0.9 为 −6.67%、s=−1 为 −11.89%），"
    "表明偏差不是单一线性标度能完全描述的。")
M.append("")
pm = ss.get("Z4_s_pm_0p1")
if pm:
    M.append("（Z4, s = ±0.1 与 Y6(a)）：σ(s=−0.1) = %.6f GeV、σ(s=+0.1) = %.6f GeV，"
             "差 %.3e GeV = O 宽度的 %s%%。"
             % (pm["sigma_s_minus_0p1"], pm["sigma_s_plus_0p1"], pm["delta_sigma_gev"],
                num(pm["delta_sigma_pct_of_O_sigma"])))
    M.append("")
dth = ss.get("dth_vs_energy_split_at_s_minus_1")
if dth:
    M.append("（能量损失与方向的分离）：Z1（无核）的 σ 相对 O = %s%%；Z2b(s=−1, δθ 保留) = %s%%；"
             "δθ 部分 = %s pp。"
             % (num(dth["rel_sigma_pct_Z1_no_kernel"]), num(dth["rel_sigma_pct_Z2b_s-1_dth_on"]),
                num(dth["dth_contribution_pp"], 3)))
    M.append("")
okv = Z.get("old_kernel_variant") or {}
if okv:
    M.append("（旧核 Z-QEDon）：Z4_oldkernel 的 σ = %.6f GeV，相对 Z4 的 %s%%（|Δσ| = %s%%）。"
             % (okv["fit_0p02"]["sigma"], num(okv["rel_vs_Z4_pct"]["rel_sigma_pct"], 3),
                num(abs(100.0 * (okv["fit_0p02"]["sigma"] - st["Z4"]["fit_0p02"]["sigma"])
                        / st["Z4"]["fit_0p02"]["sigma"]), 3)))
    M.append("")
else:
    M.append("（旧核 Z-QEDon：Z4_oldkernel 未完成，见 11 节。）")
    M.append("")

open(OUT47, "w", encoding="utf-8").write("\n".join(M))
print("wrote", OUT46, OUT47)
