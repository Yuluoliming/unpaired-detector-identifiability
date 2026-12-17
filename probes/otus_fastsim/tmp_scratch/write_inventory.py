"""D1: emit data_inventory/local_datasets.csv and .md from the verified probe facts.

Every value below was read from an actual command in this session; the command /
file that establishes it is quoted in the 5th-to-last column or in
data_inventory/raw/D1_local_scan_notes.md.
"""
import csv, json, os
from pathlib import Path

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory")
OUT.mkdir(parents=True, exist_ok=True)

HDR = ["路径", "格式", "大小", "事例数或对数", "内容字段与单位",
       "来源record或generator+version", "是否配对gen-reco", "生成脚本"]

R = []
def row(path, fmt, size, n, fields, src, paired, script):
    assert paired in ("是", "否", "部分"), paired
    R.append([path, fmt, size, n, fields, src, paired, script])

# ---- 1. 2012 DoubleMuParked reduced NanoAOD (raw input) ----
row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\data\Run2012BC_DoubleMuParked_Muons.root",
    "ROOT / reduced NanoAOD (TTree Events)", "2244449133 B (2.09 GiB)", "61,540,413 事例",
    "nMuon(uint32); Muon_pt, Muon_eta, Muon_phi, Muon_mass(float[]; GeV, rad); Muon_charge(int32[]) — 6 分支，无 gen 分支",
    "CMS Open Data Run2012 DoubleMuParked 约化双缪子 ntuple；DOI 10.7483/OPENDATA.CMS.IQLN.DBT8（otus_rebirth\\data\\README.md:5）；record 号本地文档未记",
    "否", "无下载脚本（data\\README.md:16 明说脚本不下载数据，手工放入）")

row(r"D:\otus_program_data\otus\data\Run2012BC_DoubleMuParked_Muons.root",
    "ROOT / reduced NanoAOD", "2244449133 B (2.09 GiB)", "61,540,413 事例",
    "同上 6 分支（逐字节同尺寸，[推断] 同一份文件的旧项目副本）",
    "同上 DOI（旧 OTUS 副本）", "否", "无")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\data\Run2012B_DoubleElectron.root",
    "ROOT / reduced NanoAOD", "1817796893 B (1.69 GiB)", "21,474,287 事例",
    "32 分支：run,lumi,event,PV_*; nMuon,Muon_pt,eta,phi,mass,charge,pfRelIso03_all,pfRelIso04_all,dxy,dxyErr,dz,dzErr; nElectron,Electron_*; MET_pt,MET_phi（GeV, rad）",
    "同 DOI（只用于隔离变量交叉检查的对照样本）", "否", "无")

row(r"D:\otus_program_data\otus\data\Run2012B_DoubleElectron.root",
    "ROOT / reduced NanoAOD", "1817796893 B (1.69 GiB)", "21,474,287 事例",
    "同上 32 分支", "同上 DOI（旧 OTUS 副本）", "否", "无")

# ---- 2. CERN Open Data raw files on D: ----
row(r"D:\cms_opendata\12353\DYJetsToLL.root",
    "ROOT / reduced NanoAOD (TTree Events)", "9247252629 B (8.61 GiB)", "30,458,871 事例",
    "69 分支：run,luminosityBlock,event; HLT_*; nMuon,Muon_pt,eta,phi,mass,charge,pfRelIso*,dxy,dz; nElectron,Electron_*; GenPart_pt,eta,phi,mass,pdgId,status,genPartIdx; MET_*（GeV, rad）",
    "CERN Open Data record 12353（adler32:dfd0d57c；eos/portal URL 见 otus\\pilot_delphes\\cms12353_file_list.csv）；DYJetsToLL 8 TeV 官方 MC（MadGraph+Pythia8 产生，版本未在本地文档写明）",
    "是", "otus\\scripts\\paired\\p1b_download_eos.sh（下载 + adler32 校验）")

row(r"D:\cms_opendata\7744\00C16D3B-361A-E411-9C87-001E67397A76.root",
    "ROOT / AODSIM", "3046916366 B (2.84 GiB)", "9,861 事例（Events 树）",
    "AODSIM：recoMuons_muons__RECO.obj.pfP4_；GenParticle 为 unsplit AsVector，无法读出（cms7744_reco.h5 的 note 属性原文）",
    "CERN Open Data record 7744：DYToMuMu_M-6To15_Tune4C_8TeV-pythia8 / Summer12_DR53X / AODSIM / PU_S10_START53_V19-v1（p1b_download_eos.sh:46）",
    "否", "otus\\scripts\\paired\\p1b_download_eos.sh")

row(r"D:\cms_opendata\7744\00D397DB-C319-E411-A9E3-001E67398142.root",
    "ROOT（占位）", "26 B", "0 事例",
    "空文件，下载未完成（同目录另一文件 adler32 未校验通过即中断）",
    "record 7744 的第二个文件（p1b_download_eos.sh:56）", "否", "p1b_download_eos.sh（失败残留）")

# ---- 3. pair-level reco datasets (otus_rebirth) ----
row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\datasets\dimuon_pairs_v1\part-*.npz (19 shards) + manifest.json",
    "NPZ (numpy savez_compressed)", "3687481019 B (3.43 GiB, 20 文件)", "74,624,201 OS 对",
    "pt1,eta1,phi1,q1,pt2,eta2,phi2,q2 (GeV, rad, e); m,pt (GeV), y (rapidity), phi (rad); deta,dphi; nMuon(uint16); event_id(int64)",
    "由 DoubleMuParked 约化 NanoAOD 派生（manifest.json.source 指向 otus_rebirth\\data\\Run2012BC_DoubleMuParked_Muons.root）；选择 nMuon>=2, pT>3.5 GeV, |eta|<2.4, OS",
    "否", "otus_rebirth\\code\\make_pairs.py（--sign os）")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\datasets\dimuon_pairs_ss_v1\part-*.npz (14 shards) + manifest.json",
    "NPZ", "2655641149 B (2.47 GiB, 15 文件)", "54,051,396 SS 对",
    "同上 16 列（同号对，用于组合背景的数据驱动手柄）",
    "同源；选择 nMuon>=2, pT>3.5 GeV, |eta|<2.4, same-sign",
    "否", "otus_rebirth\\code\\make_pairs.py（--sign ss）")

# ---- 4. gen-reco paired datasets ----
row(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\paired\delphes_pilot_pairs.h5",
    "HDF5 schema_version=1", "10496888 B (10.0 MiB)", "242,000 行（50,000 主+misspec 对 + 192,000 replica 对）",
    "truth(N,2,4), reco(N,2,4): (px,py,pz,E) GeV, float32, slot 序 mu- 后 mu+; match_status(int8: 0 both,1 one,2 none,3 ambiguous,4 truth outside envelope); delta_r(N,2); row_index; split; component_id; replay_* 组 reco(64,1000,2,4)",
    "MadGraph_aMC 3.7.0 + Pythia8 8.317 prior → Delphes 3.5.1 + pinned card dimuon_lowmass_muononly.tcl；197 runs / 242,000 events / 125.9 s（otus\\deliverables\\delphes_pilot_audit_2026-10-07.md:102）",
    "是", "otus\\scripts\\paired\\run_delphes_pilot.sh + build_lowmass_cards.py + paired_delphes.py")

row(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\calibration\delphes_pairs_calib.h5",
    "HDF5 schema_version=1", "1023672 B (1.0 MiB)", "12,500 行（jpsi/upsilon1s/z/misspec_jpsi/misspec_z 各 2,500）",
    "同 schema：truth,reco(N,2,4) GeV, match_status, delta_r, row_index, split, component_id（无 replay 组）",
    "同 generator + 同 pinned card，seed 20261018（与 P1a 的 20261007 不相交）；6 runs（RUN_MANIFEST.tsv）",
    "是", "pilot_delphes\\calibration\\run_delphes_calib.sh + paired_delphes.py（命令见 calibration\\README.md:77）")

row(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\opendata\DYJetsToLL_pairs_1m.h5",
    "HDF5", "357139391 B (340 MiB)", "1,000,000 对（其中 both=166,649；one=73,254；none=659,396；ambiguous=3；outside_envelope=100,698）",
    "truth(1e6,2,4), reco(1e6,2,4): (px,py,pz,E) GeV; gen_index(1e6,2); match_status(int8); extra_reco_muons(int16); row_index(30,458,871); split(30,458,871)",
    "CERN Open Data record 12353 的本地派生物（source_file 属性 = D:\\cms_opendata\\12353\\DYJetsToLL.root, adler32:dfd0d57c, sha256 7e7831ad…2a5e）；配对规则 genPartIdx + charge/ΔR<0.1",
    "是", "otus\\scripts\\paired\\cms_opendata_adapter.py")

row(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\opendata\cms7744_reco.h5",
    "HDF5", "106344 B (104 KiB)", "2,222 对（来自 9,861 事例）",
    "event(2222,); mass(2222,) GeV; pair(2222,2,4) (px,py,pz,E) GeV — 仅 reco",
    "record 7744 AODSIM（source_file 属性指向 D:\\cms_opendata\\7744\\00C16D3B-…root）；note 明文：gen 不能读",
    "否", "otus\\scripts\\paired\\extract_cms7744_reco.py")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\sim\jpsi_reco.npz",
    "NPZ", "16393347 B (15.6 MiB)", "200,000 对",
    "truth_m(float64, 恒 3.0969 GeV), truth_pt,truth_y,truth_pt1,truth_eta1,truth_pt2,truth_eta2(float64); reco_m,reco_pt,reco_y,reco_phi,reco_pt1,reco_eta1,reco_phi1,reco_pt2,reco_eta2,reco_phi2(float32)（GeV, rad）",
    "J/psi prior（otus\\data\\jpsi_unified_bare_tms10.hdf5）经 otus_rebirth 响应模型模拟后抽样 [推断]（依据：simulate.py:23 的 --region jpsi 文档行；文件内 truth_m 恒 3.0969、truth_/reco_ 成对存在）",
    "是", "otus_rebirth\\code\\ml\\simulate.py --region jpsi --n 200000 --out work/sim/jpsi_reco.npz（simulate.py:23 文档行）")

row(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\hepmc2\{jpsi,upsilon1s,z}.hepmc2 + *.truth.npz + replay_*",
    "HepMC2 文本 + NPZ", "15315369 B (14.6 MiB, 18 文件)", "各 10,000 对（replay_* 各 1,000 对）",
    "truth.npz: four_vectors(N,2,4) float32 GeV; row_index(int64); component_id(int16); weight(float64)",
    "otus\\data 下 unified prior hdf5 → HepMC2（Delphes 的 gen 输入）",
    "否", "otus\\scripts\\prior_build\\prior_to_hepmc2.py")

# ---- 5. generator priors (gen-only, feed the paired samples) ----
row(r"D:\otus_program_data\otus\data\z_unified_bare_tms22p8.hdf5",
    "HDF5 (FDL: 组 FDL, 数据集 zData)", "28604860 B (27.3 MiB)", "697,180 对",
    "zData(N,8) = mu-_px,py,pz,E, mu+_px,py,pz,E（GeV）; component_id(int16); weight(float64)",
    "MG5_aMC 3.7.0 + Pythia8 8.317 + LHAPDF 6.5.6 + HepMC 2.06.09, PDF NNPDF31_lo_as_0130（h5 根属性）；窗口 [70,110] → [83.7,98.68] GeV",
    "否", "otus\\scripts\\prior_build\\finalise_prior.py（--out data/z_unified_bare_tms22p8.hdf5）")

row(r"D:\otus_program_data\otus\data\jpsi_unified_bare_tms10.hdf5",
    "HDF5 (FDL)", "71210871 B (67.9 MiB)", "1,736,351 对",
    "同上 8 动量分量（GeV）+ component_id + weight",
    "同上 generator；窗口 [3.0369,3.1569] → [2.942,3.252] GeV；analysis_muon_pt 3.0 GeV",
    "否", "otus\\scripts\\prior_build\\finalise_prior.py")

row(r"D:\otus_program_data\otus\data\upsilon_unified_bare_tms10.hdf5",
    "HDF5 (FDL)", "135148895 B (128.9 MiB)", "3,295,815 对",
    "同上（含 Upsilon 1S/2S/3S 与 continuum 分量，component_id 区分）",
    "同上 generator；窗口 [8.5,11.5] → [8.987,10.873] GeV",
    "否", "otus\\scripts\\prior_build\\finalise_prior.py")

row(r"D:\otus_program_data\otus\data\upsilon_prior_continuumReweighted.hdf5",
    "HDF5 (FDL)", "33018680 B (31.5 MiB)", "1,000,000 对",
    "zData(N,8) GeV + component_id；component_counts = continuum 809,500 / 1S 127,600 / 2S 38,200 / 3S 2,470",
    "Pythia8 8.317；按 CMS 拟合出的分量比例重加权（属性 composition_scope=CMS-fit-derived）",
    "否", "重加权脚本未在 scripts/prior_build 中定位 [推断]")

row(r"D:\otus_program_data\otus\data\cms_dymumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_70_110_1M.hdf5",
    "HDF5 (FDL)", "27125144 B (25.9 MiB)", "1,000,000 对",
    "zData(N,8) GeV；属性含 columns 与 events_after_fiducial_selection_before_subsample=1,036,875",
    "MG5_aMC 3.7.0 + Pythia8 8.317，CKKW-L 合并，0j1j，sqrt(s)=8 TeV，fiducial 70–110 GeV",
    "否", "旧 OTUS 构建脚本（未在 scripts/ 中定位）[推断]")

row(r"D:\otus_program_data\otus\data\cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5",
    "HDF5 (FDL)", "26915438 B (25.7 MiB)", "1,000,000 对",
    "zData(N,8) GeV + component_id（jpsi 850,000 / continuum 150,000）",
    "MG5_aMC 3.7.0 + Pythia8 8.317，CKKW-L 0j1j 8 TeV，窗口 3.0369–3.1569 GeV，已重加权",
    "否", "旧 OTUS 构建脚本（未定位）[推断]")

row(r"D:\otus_program_data\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5",
    "HDF5 (FDL)", "27260087 B (26.0 MiB)", "1,000,000 对",
    "zData(N,8) GeV + component_id（continuum 809,500 / 1S 127,600 / 2S 38,200 / 3S 2,470）",
    "Pythia8 8.317（属性无 MadGraph_version）；0j1j 8 TeV，窗口 8.5–11.5 GeV",
    "否", "旧 OTUS 构建脚本（未定位）[推断]")

# ---- 6. otus_rebirth zpriors ----
row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors\mg5_pythia_z.csv",
    "CSV (文本)", "8475781 B (8.1 MiB)", "90,078 行（build report 取质量窗后 87,655 对，切掉 2,423）",
    "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2（GeV, GeV, rapidity, rad, rad, e）",
    "MG5 + Pythia8 的 Z→μμ 产生（脚本未在 otus_rebirth\\code 中定位）[推断]",
    "否", "未定位 [推断]")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors\continuum_z.csv",
    "CSV", "92896611 B (88.6 MiB)", "893,687 行",
    "同上 13 列；source 恒为 continuum_z",
    "MG5 `p p > mu+ mu-` 连续谱、带标签（otus_rebirth\\code\\ml\\continuum_decomposition.py:18 原文）",
    "否", "未定位 [推断]")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors\zwriter_v2.csv",
    "CSV", "72391630 B (69.0 MiB)", "769,857 行（jpsi 300,000 / psi2s 270,805 / ups1s 17,262 / ups2s 4,888 / z 176,902）",
    "同上 13 列（source 列区分 5 个来源）",
    "混合 onia + Z 生成样本（MG5/Pythia，具体版本本地未记）[推断]",
    "否", "未定位 [推断]")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors\zwriter_raw.csv",
    "CSV", "17080059 B (16.3 MiB)", "181,553 行（jpsi 4,042 / ups1s 167 / psi2s 433 / ups2s 9 / z 176,902）",
    "同上 13 列",
    "同上；otus_rebirth\\code\\ml\\zprior.py:29 把它作为 RAW 输入",
    "否", "otus_rebirth\\code\\ml\\zprior.py（--build 读入）")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors\zwriter_big.csv",
    "CSV", "2011136 B (1.9 MiB)", "21,474 行（jpsi 18,720 / ups1s 756 / psi2s 1,930 / ups2s 68）",
    "同上 13 列；质量范围 3.096–10.023 GeV",
    "同上 [推断]", "否", "未定位 [推断]")

row(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\zpriors\dimuon_zprior.npz",
    "NPZ", "38451832 B (36.7 MiB)", "680,610 对（z 87,655 / ups2s 4,888 / psi2s 270,805 / jpsi 300,000 / ups1s 17,262）",
    "键名 '<source>__<column>'，column ∈ m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2（GeV, rad, e）",
    "由 mg5_pythia_z.csv + zwriter_v2.csv 合成（zprior_build_report.json）",
    "否", "otus_rebirth\\code\\mc\\build_zprior_npz.py")

# ---- 7. raw generator output (MG5) and raw Delphes output ----
row(r"D:\MG5_aMC_v3_7_0\MG5_aMC_v3_7_0\<12 个 *_0j1j_8tev / *_ptj5_8tev 过程目录>\Events\...\unweighted_events.lhe.gz",
    "LHE.gz (gzip 文本)", "14419122911 B (13.4 GiB；Events 下 93 文件，其中 44 个 .lhe.gz)", "未逐 run 统计（[推断] 每 run 十万量级 parton 事例）",
    "LHE parton-level（MG5 未加权事件：<event> 块含初末态粒子 px,py,pz,E,m）——parton 级，Pythia 淋浴另跑，μ 对在下游 hdf5 prior",
    "MG5_aMC 3.7.0（目录名 MG5_aMC_v3_7_0 + 各 run banner 的 <MGVersion>）；旧 macOS 树 /mnt/hgfs/MG5_aMC_v3_7_0 的副本",
    "否", "MG5_aMC 生成（无仓库内驱动脚本，run 目录自带 Cards/ 与 Events/）")

row(r"\\wsl$\Ubuntu\home\ahrixmarin\delphes_pilot\root\*.root",
    "ROOT (Delphes 3.5.1 输出)", "187662576 B (179 MiB；197 文件)", "242,000 事例 / 197 runs",
    "Delphes 树（Muon/Electron/Jet/MET 等分支，未逐分支展开——原始产物，配对版已在上方 delphes_pilot_pairs.h5）",
    "Delphes 3.5.1 + pinned card；MANIFEST 在 \\wsl$\\Ubuntu\\home\\ahrixmarin\\delphes_pilot\\RUN_MANIFEST.tsv",
    "否", "otus\\scripts\\paired\\run_delphes_pilot.sh（配对版见 delphes_pilot_pairs.h5）")

# ---------- write CSV ----------
with open(OUT / "local_datasets.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(HDR)
    w.writerows(R)

# ---------- write MD ----------
def esc(s):
    return s.replace("|", "\\|")

md = []
md.append("# 本地数据集清单（D1）\n")
md.append("生成方式：本表由 `tmp/write_inventory.py` 从实测探针结果写出；每一行的数值都对应一次实际执行过的命令，"
          "证据链见 [`raw/D1_local_scan_notes.md`](raw/D1_local_scan_notes.md)。"
          "「是否配对 gen-reco」只取 是 / 否 / 部分；未直接看到证据的判断标 **[推断]**。\n")
md.append(f"共 {len(R)} 行。\n")
md.append("## 表格\n")
md.append("| # | 路径 | 格式 | 大小 | 事例数或对数 | 内容字段与单位 | 来源 | 配对 gen-reco | 生成脚本 |")
md.append("|---|---|---|---|---|---|---|---|---|")
for i, r in enumerate(R, 1):
    md.append("| " + " | ".join([str(i)] + [esc(x) for x in r]) + " |")

md.append("\n## 结论（摘要）\n")
md.append("- **2012 DoubleMuParked 的约化 NanoAOD 原始文件在本地**：`otus_rebirth\\data\\Run2012BC_DoubleMuParked_Muons.root`，"
          "2,244,449,133 B / 61,540,413 事例 / 6 分支；`otus\\data\\` 下有一份同尺寸副本。**没有 gen 分支**，纯 reco。\n")
md.append("- **record 12353 不是引用，本地真的有**：`D:\\cms_opendata\\12353\\DYJetsToLL.root`，9,247,252,629 B / 30,458,871 事例 / 69 分支，"
          "adler32:dfd0d57c 与 `otus\\pilot_delphes\\cms12353_file_list.csv` 一致；其配对派生集 `DYJetsToLL_pairs_1m.h5` 的 both 计数正是 "
          "**166,649**——邮件里那个数字来自这个本地文件，不是外部引用。\n")
md.append("- **配对 gen-reco 数据集共 5 个（含 1 个派生）**：`delphes_pilot_pairs.h5`（242,000 行）、`delphes_pairs_calib.h5`（12,500 行）、"
          "`DYJetsToLL_pairs_1m.h5`（1,000,000 对 / 166,649 双侧匹配）、`jpsi_reco.npz`（200,000 对）；再加 record 12353 的原始配对能力"
          "（Muon_genPartIdx + GenPart_*）。\n")
md.append("- **旧 OTUS 的 197-run / 242k 基准是「本地文件 + WSL 原始 ROOT」两段**：配对产物在仓库里（10.0 MiB），"
          "Delphes 原始 ROOT 仍在 WSL ext4 `~/delphes_pilot/root/`（经 `\\\\wsl$\\Ubuntu\\...` 实测 197 文件 / 187,662,576 B）。\n")
md.append("- **MG5 原始输出也在本地**：`D:\\MG5_aMC_v3_7_0\\MG5_aMC_v3_7_0\\` 下 12 个 0j1j/8tev 过程目录带 `Events/*/unweighted_events.lhe.gz`，"
          "Events 合计 93 文件 / 14,419,122,911 B。\n")
md.append("- **两个 pair 数据集都是纯 reco**（`dimuon_pairs_v1` 74,624,201 对、`dimuon_pairs_ss_v1` 54,051,396 对），没有 gen 对照；"
          "gen-reco 配对只能靠 Delphes 基准与 record 12353。\n")
md.append("- 逐格 μ 数（D4 网格）见 `raw/D1_cells_*.json`，共 15 个文件：pilot 8 组、calib 5 组、DYJetsToLL 1 组、jpsi_reco 1 组。\n")

(OUT / "local_datasets.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("rows:", len(R))
print("csv :", OUT / "local_datasets.csv", os.path.getsize(OUT / "local_datasets.csv"))
print("md  :", OUT / "local_datasets.md", os.path.getsize(OUT / "local_datasets.md"))
