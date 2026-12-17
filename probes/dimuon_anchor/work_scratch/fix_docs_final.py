import pathlib, json
pp = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position_v7.json").read_text(encoding="utf-8"))
ps = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/paper_plots/plot_summary.json").read_text(encoding="utf-8"))["plots"]
d = pathlib.Path("docs")
jobs = []

def edit(path, pairs):
    p = pathlib.Path(path)
    s = p.read_text(encoding="utf-8")
    n = 0
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new); n += 1
    p.write_text(s, encoding="utf-8", newline="\n")
    jobs.append((path, n, len(pairs)))

# peak value everywhere it is a claim (0.0054 -> 0.0075)
edit(d/"ml/02_zx_transport_design.md", [("0.0054 pp", "0.0075 pp")])
edit(d/"ml/03_goal_reassessment.md", [("0.0054 pp", "0.0075 pp")])
edit(d/"ml/04_encoder_decoder_design.md",
     [("**28/36**、Υ 峰位 0.0054 pp", "**29/36**、Υ 峰位 0.0075 pp")])
edit(d/"ml/01_simulator_validation.md",
     [("0.0054 pp", "0.0075 pp"),
      ("−0.163% | 3.09292 | −0.1285% | 0.034 pp", "−0.128% | 3.09292 | −0.129% | 0.0006 pp"),
      ("−0.147%** | 9.44692 | −0.1415%", "−0.134%** | 9.44692 | −0.141%")])
edit(d/"paper/00_venue_analysis.md",
     [("逐桶质量闭合 **28/36（78%）**，中位 0.964–0.984",
       "逐桶质量闭合 **29/36（81%）**，中位 1.004–1.023"),
      ("峰位 **0.0054 pp**", "峰位 **0.0075 pp**")])

# the chi2 summary line
chi = (f"| 论文图闭合 | J/ψ χ²/ndf {ps['ratio_data_simulator_jpsi_mass.png']['chi2_ndf']:.1f} / 中位 "
       f"{ps['ratio_data_simulator_jpsi_mass.png']['median_ratio']:.3f}；ψ(2S) "
       f"{ps['ratio_data_simulator_psi2s_mass.png']['chi2_ndf']:.1f} / "
       f"{ps['ratio_data_simulator_psi2s_mass.png']['median_ratio']:.3f}；**Υ(1S) "
       f"{ps['ratio_data_simulator_ups1s_mass.png']['chi2_ndf']:.1f} / "
       f"{ps['ratio_data_simulator_ups1s_mass.png']['median_ratio']:.3f}**（v7） |")
p = pathlib.Path("ENGINEERING_SUMMARY.md")
s = p.read_text(encoding="utf-8")
import re
m = re.search(r"\| 论文图闭合 \|[^\n]*\n", s)
if m:
    s = s.replace(m.group(0), chi + "\n"); jobs.append(("ENGINEERING_SUMMARY.md chi2", 1, 1))
else:
    jobs.append(("ENGINEERING_SUMMARY.md chi2", 0, 1))
p.write_text(s, encoding="utf-8", newline="\n")

for path, n, tot in jobs:
    print(f"  {n}/{tot}  {path}")
