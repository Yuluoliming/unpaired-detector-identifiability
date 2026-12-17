"""T4c K4 -> report section 3 (markdown on stdout, from the six manifests)."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/biased_v1")
STATES = [("jpsi", 443), ("psi2s", 100443), ("ups1s", 553)]
NAME = {"jpsi": "J/ψ", "psi2s": "ψ(2S)", "ups1s": "Υ(1S)"}


def load(s, sub, suffix):
    p = os.path.join(OUT, f"{s}_{sub}_biased_v1{suffix}_manifest.json")
    return json.load(open(p)) if os.path.isfile(p) else None


def main(suffix=""):
    print("## 3 K4 生产")
    print()
    print("设置见 §2.4；同一共振的 nofsr/fsr 两套使用同一组种子、同一份偏置与单态限制设置，"
          "只差 `HadronLevel:QED` 一个开关（R4）。生成器 `code/t4c_onia_bias_gen.cc`，"
          "二进制 `~/t4c_work/t4c_onia_bias_gen`；每批 6,000 事例；生产端存储筛选为两个末态 μ 都 "
          "`pT > 2.5 GeV`、`|eta| < 2.5`。")
    print()
    print("### 3.1 生产统计（数字出处：`work/priors/biased_v1/<state>_<subset>_biased_v1_manifest.json` → `production`）")
    print()
    hdr = ("| 共振 | 套 | 批数 | 事例 | 含目标态（任意位置） | 恰好两 μ | 存储行 | 权重和 | 权重平方和 | "
           "截面 (nb) | 墙钟合计 (s) |")
    print(hdr)
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s, sid in STATES:
        for sub in ("nofsr", "fsr"):
            m = load(s, sub, suffix)
            if not m:
                continue
            p = m["production"]
            sg = p["sigma_gen_nb"]
            print("| %s | %s | %d | %s | %s | %s | %s | %.1f | %.1f | %.6g | %.0f |" % (
                NAME[s], "FSR off" if sub == "nofsr" else "FSR on", p["n_batches"],
                f"{p['n_events_total']:,}", f"{p['n_has_state']:,}", f"{p['n_two_mu']:,}",
                f"{p['n_stored']:,}", p["sumw_stored"], p["sumw2_stored"], sg[0], p["wall_s_sum"]))
    print()
    print("每批的 `seed`、`events`、`has`、`two_mu`、`stored`、`sumw`、`sumw2`、`sigmaGen` 与墙钟见同名 "
          "`_batches.json`。")
    print()
    print("### 3.2 锚点窗口内逐格 N_eff（16 格 = ieta 0–3 × ipt 1–4；数字出处：manifest → `anchor_window.neff_per_cell_16`）")
    print()
    print("行 = ieta（|eta| 0–0.6 / 0.6–1.2 / 1.2–1.8 / 1.8–2.4），列 = ipt（pbarT 5–8 / 8–15 / 15–40 / 40–200 GeV）。")
    print()
    for s, sid in STATES:
        for sub in ("nofsr", "fsr"):
            m = load(s, sub, suffix)
            if not m:
                continue
            a = m["anchor_window"]
            print("**%s，%s**（窗内行 %s，Σw = %.1f，N_eff 总 = %.1f，12 训练格最小 %.1f，16 格最小 %.1f）"
                  % (NAME[s], "FSR off" if sub == "nofsr" else "FSR on",
                     f"{a['n_rows_in_window']:,}", a["sum_w"], a["n_eff_total"],
                     a["min_neff_12"], a["min_neff_16"]))
            print()
            print("| ieta \\ ipt | 5–8 | 8–15 | 15–40 | 40–200 |")
            print("|---|---|---|---|---|")
            for i in range(4):
                row = [a["neff_per_cell_16"][i * 4 + j] for j in range(4)]
                print("| %d | %s |" % (i, " | ".join("%.1f" % x for x in row)))
            print()
    print("### 3.3 与 K2 目标（每格 N_eff ≥ 1e4）的差距")
    print()
    n_ok = 0
    n_tot = 0
    worst = []
    for s, sid in STATES:
        for sub in ("nofsr", "fsr"):
            m = load(s, sub, suffix)
            if not m:
                continue
            a = m["anchor_window"]
            ok = sum(1 for x in a["neff_per_cell_16"] if x >= 1e4)
            n_ok += ok
            n_tot += 16
            worst.append((a["min_neff_16"], NAME[s], sub))
    worst.sort()
    print("%d/%d 个（共振 × 套 × 格）达到 1e4；16 格最小值最小的是 %s（%s）= %.1f。"
          % (n_ok, n_tot, worst[0][1] if worst else "-", worst[0][2] if worst else "-",
             worst[0][0] if worst else 0.0))
    print()
    print("缺口原因：K3 实测单位 CPU 秒的最差格产出即只有 1e-3–1e-2 N_eff（§2.2），"
          "本轮墙钟上限 7 h × 24 进程（可用 25,200 s）不足以把最差格抬到 1e4。")
    print()
    print("### 3.4 规模与耗时")
    print()
    tot_ev = tot_rows = tot_wall = 0
    for s, sid in STATES:
        for sub in ("nofsr", "fsr"):
            m = load(s, sub, suffix)
            if not m:
                continue
            tot_ev += m["production"]["n_events_total"]
            tot_rows += m["qc"]["n_rows"]
            tot_wall += m["production"]["wall_s_sum"]
    print("六套合计：事例 %s，存储行 %s，批次墙钟合计 %.0f s（= %.1f CPU·小时）；"
          "每个共振的 nofsr/fsr 两套并行跑在同一组 24 个进程上。" % (
              f"{tot_ev:,}", f"{tot_rows:,}", tot_wall, tot_wall / 3600.0))
    print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
