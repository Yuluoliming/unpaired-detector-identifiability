# -*- coding: utf-8 -*-
import csv, json, os, datetime
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
rows = [
 ["K1","High-precision measurement of the W boson mass with the CMS experiment","CMS Collaboration","2026","Nature 652 (2026) 321","已核实","2412.13872","2860928","arXiv API（primary hep-ex，2024-12-18 提交）+ INSPIRE recid 2860928；DOI 10.1038/s41586-026-10168-5"],
 ["K2","W-like measurement of the Z boson mass using dimuon events collected in pp collisions at sqrt(s) = 7 TeV","CMS Collaboration","2016","CMS-PAS-SMP-14-007","已核实","—","1429936","INSPIRE recid 1429936，report_numbers=CMS-PAS-SMP-14-007，earliest_date 2016；无 arXiv/DOI/urls 字段"],
 ["K3","Performance of CMS muon reconstruction in pp collision events at sqrt(s) = 7 TeV","CMS Collaboration","2012","JINST 7 (2012) P10002","已核实","1206.4071","1118729","arXiv API + INSPIRE recid 1118729；DOI 10.1088/1748-0221/7/10/P10002"],
 ["K4","MuScleFit（CMS μ 动量刻度校准工具）","—","—","—","UNVERIFIED","—","—","arXiv all:MuScleFit 返回 0 条；INSPIRE 检索 MuScleFit 仅命中 1206.4071（K3）；未见独立发表的工具论文，工具名只在 K3 正文出现"],
 ["K5","Overcoming catastrophic forgetting in neural networks","Kirkpatrick, J. et al.","2017","PNAS 114 (2017) 3521-3526","已核实","1612.00796","—","arXiv API；Crossref DOI 10.1073/pnas.1611835114 → PNAS，2017-03-14"],
 ["K6","Sloppiness and Emergent Theories in Physics, Biology, and Beyond","Transtrum, M. K. et al.","2015","J. Chem. Phys. 143 (2015)","已核实","1501.07668","—","arXiv API；Crossref DOI 10.1063/1.4923066（Crossref 标题作 Perspective: Sloppiness and emergent theories...）"],
 ["K7","Universally Sloppy Parameter Sensitivities in Systems Biology Models","Gutenkunst, R. N. et al.","2007","PLoS Comput. Biol. 3 (2007) e189","已核实","—","—","Crossref DOI 10.1371/journal.pcbi.0030189（2007 正式版；同题 .eor 记录为 2005 early online release，未采用）"],
 ["K8","Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood","Raue, A. et al.","2009","Bioinformatics 25 (2009) 1923-1929","已核实","—","—","Crossref DOI 10.1093/bioinformatics/btp358，2009-06-08"],
 ["P018","FlashSim: Accelerating HEP simulation with an end-to-end Machine Learning framework","Vaselli, M. et al.","2024","EPJ Web Conf. 295 (2024) 09020","已核实（全文待 B4 取）","—","2785026","INSPIRE recid 2785026；DOI 10.1051/epjconf/202429509020"],
 ["P040","End-to-end simulation of particle physics events with Flow Matching and generator Oversampling","Vaselli, F. et al.","2024","Mach. Learn. Sci. Tech. 5 (2024) 035007","已核实（全文可得）","2402.13684","2760415","arXiv API + INSPIRE recid 2760415；DOI 10.1088/2632-2153/ad563c；ar5iv HTTP 200"],
 ["P061","Chained Quantile Morphing with Normalizing Flows","Bright-Thonney, S. et al.","2023","—","已核实（全文可得）","2309.15912","2703877","arXiv API + INSPIRE recid 2703877（无期刊信息）；ar5iv HTTP 200"],
 ["P173","Flows for Flows: Morphing one Dataset into another with Maximum Likelihood Estimation","Golling, T. et al.","2023","Phys. Rev. D 108 (2023) 096018","已核实（全文可得）","2309.06472","2697177","arXiv API + INSPIRE recid 2697177；DOI 10.1103/PhysRevD.108.096018；ar5iv HTTP 200"],
]
with open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/seeds_t2b.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f); w.writerow(["线索编号","标题","作者","年份","期刊","是否核实","arXiv","INSPIRE号","核实依据"]); w.writerows(rows)
print("wrote",len(rows),"rows")
now=datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
add = "\n## 1. B1 线索核实（完成）\n\n- 完成时间：%s。结果表 lit/seeds_t2b.csv（12 行：K1–K8 + P018/P040/P061/P173）；查询记录 lit/raw/t2b/queries.json；原始响应 lit/raw/t2b/。\n- 核实结论：K1/K2/K3/K5/K6/K7/K8 与 P018/P040/P061/P173 全部核实；K4（MuScleFit）记为 UNVERIFIED——arXiv 无独立条目，INSPIRE 检索仅命中 K3（1206.4071），工具名只在 K3 正文出现，未见独立发表的工具论文。\n- 元数据要点：K1 Nature 652 (2026) 321；K2 为 CMS-PAS-SMP-14-007（INSPIRE recid 1429936，无 arXiv/DOI）；K5 经 Crossref DOI 确认为 PNAS 114 (2017) 3521；K6 J. Chem. Phys. 143 (2015)；K7 采用 2007 正式版 DOI，未采用 2005 .eor；K8 Bioinformatics 25 (2009) 1923。\n- 全文预检：P040/P061/P173 的 ar5iv 页面 HTTP 200；P018 有 DOI（EPJ Web Conf. 开放出版，B4 取全文）；K1 为 Nature，B4 优先试 arXiv PDF。\n- 其他发现：INSPIRE title 检索 muon momentum scale 仅 2 条，其中 recid 1467677（ATLAS 8 TeV μ 动量 scale/resolution）未在 T2 目录内，留给 B2 判定是否入池。\n" % now
open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T2b_STATUS.md","a",encoding="utf-8").write(add)
print("status appended", now)
