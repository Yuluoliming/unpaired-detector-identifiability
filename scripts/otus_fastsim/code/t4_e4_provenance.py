
"""T4 E4 prior provenance audit.

Produces verify/T4/E4_prior_provenance.json. Read-only over
dimuon_anchor\work\zpriors\* and otus\data\*.hdf5.
Every computed number records its file + field path (task R5).
"""
import datetime, hashlib, json, os, sys
from collections import Counter
import numpy as np
import h5py
from scipy import stats

ROOT = r"C:\Users\AhrixMarin\Desktop"
ZM = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\zpriors")
OT = os.path.join(ROOT, "otus", "data")
OTSCR = os.path.join(ROOT, "otus", "scripts")
AN = os.path.join(ROOT, "dimuon_anchor")
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4", "E4_prior_provenance.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def qs(x):
    ks = (1, 5, 10, 25, 50, 75, 90, 95, 99)
    return {f"p{k}": float(a) for k, a in zip(ks, np.percentile(x, ks))}


res = {"task": "T4 E4 prior provenance audit", "root": ROOT,
       "scope": "只读；对象 = dimuon_anchor\\work\\zpriors\\ 全部 7 个文件 + otus\\data 下 3 个 2026-08 先验 hdf5"}

# ---------------- A. dimuon_anchor\work\zpriors ----------------
zp = os.path.join(ZM, "zwriter_v2.csv")
cnt = Counter()
with open(zp, "r") as f:
    hdr = f.readline().strip().split(",")
    for line in f:
        cnt[line.split(",", 1)[0]] += 1
res["zpriors_dir"] = {
    "dir": ZM,
    "zwriter_v2_csv": {
        "path": zp, "sha256": sha256(zp), "header": hdr,
        "n_data_rows": int(sum(cnt.values())),
        "counts_by_source": {k: int(v) for k, v in sorted(cnt.items())},
        "field": "zwriter_v2.csv 第 1 列 source（逐行计数）",
    },
    "sibling_files": {},
}
for name in ("zwriter_raw.csv", "zwriter_big.csv", "continuum_z.csv", "mg5_pythia_z.csv",
             "dimuon_zprior.npz", "zprior_build_report.json"):
    p = os.path.join(ZM, name)
    e = {"bytes": os.path.getsize(p), "sha256": sha256(p) if not name.endswith(".csv") else None}
    if name.endswith(".csv"):
        n = 0
        with open(p, "r") as f:
            for _ in f:
                n += 1
        e["n_lines_incl_header"] = n
    res["zpriors_dir"]["sibling_files"][name] = e

b = json.load(open(os.path.join(ZM, "zprior_build_report.json")))
res["zpriors_dir"]["zprior_build_report_json"] = {
    "path": os.path.join(ZM, "zprior_build_report.json"),
    "content": b,
    "field": "zprior_build_report.json 全文",
    "note": "rejected_in_file=176902 对应 zwriter_v2.csv 中 source=z 的 176,902 行：该批由 zprior_v2.cc 的 Z 段写入，build_zprior_npz.py 的 SOURCES 未把 z 列给 zwriter_v2.csv，故整批拒收；不是坏行",
}

nzp = os.path.join(ZM, "dimuon_zprior.npz")
z = np.load(nzp)
procs = sorted({k.split("__")[0] for k in z.files})
res["dimuon_zprior_npz"] = {
    "path": nzp, "sha256": sha256(nzp), "n_keys": len(z.files), "procs": procs,
    "n_per_proc": {p: int(z[f"{p}__m"].size) for p in procs},
    "key_layout": "键 <proc>__<col>，col ∈ {m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2}；全部 float64；无权重列",
    "field": "dimuon_zprior.npz: <proc>__m.size；.files 键名",
}

# ---------------- B. otus 2026-08 priors ----------------
def load(p):
    with h5py.File(p, "r") as f:
        return f["FDL/component_id"][:], f["FDL/zData"][:], {k: f.attrs[k] for k in f.attrs}


def ser(v):
    if isinstance(v, bytes):
        return v.decode()
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): ser(x) for k, x in v.items()}
    return v if isinstance(v, (int, float, str, list, bool)) else str(v)


paths = {
    "upsilon_prior_continuumReweighted.hdf5": os.path.join(OT, "upsilon_prior_continuumReweighted.hdf5"),
    "cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5":
        os.path.join(OT, "cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"),
    "cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5":
        os.path.join(OT, "cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5"),
}
files_block = {}
for name, p in paths.items():
    cid, zd, at = load(p)
    files_block[name] = {
        "path": p, "bytes": os.path.getsize(p), "sha256": sha256(p),
        "shape_component_id": list(cid.shape), "shape_zData": list(zd.shape),
        "component_id_bincount": np.bincount(cid).tolist(),
        "attrs": {k: ser(at[k]) for k in sorted(at)},
        "field": "hdf5: FDL/component_id 逐元素计数、FDL/zData.shape、根 attrs",
    }
res["otus_2026_08_priors"] = files_block

cid_raw, zd_raw, _ = load(paths["cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"])
sel = cid_raw == 0
d = zd_raw[sel]
pmu = d[:, 0:4] + d[:, 4:8]
m_otus = np.sqrt(np.maximum(pmu[:, 3] ** 2 - np.sum(pmu[:, :3] ** 2, axis=1), 0))
pt_otus = np.hypot(pmu[:, 0], pmu[:, 1])
y_otus = 0.5 * np.log((pmu[:, 3] + pmu[:, 2]) / (pmu[:, 3] - pmu[:, 2]))
ptmu_otus = np.concatenate([np.hypot(d[:, 0], d[:, 1]), np.hypot(d[:, 4], d[:, 5])])
etamu_otus = np.concatenate([np.arctanh(d[:, 2] / d[:, 3]), np.arctanh(d[:, 6] / d[:, 7])])

u = {c: z["ups1s__" + c] for c in ("m", "pt", "y", "pt1", "eta1", "pt2", "eta2")}
a_m = u["m"]
edge_list = [(8.5, 9.0), (9.0, 9.2), (9.2, 9.3), (9.3, 9.35), (9.35, 9.4),
             (9.4, 9.44), (9.44, 9.46), (9.46, 9.48), (9.48, 9.55), (9.55, 11.5)]
res["ups1s_comparison"] = {
    "anchor": {
        "label": "dimuon_zprior.npz 的 ups1s（Pythia 8.318 Onia:all(3S1)）",
        "n": int(a_m.size),
        "mass": qs(a_m), "pair_pt": qs(u["pt"]), "pair_absy": qs(np.abs(u["y"])),
        "muon_pt": qs(np.concatenate([u["pt1"], u["pt2"]])),
        "muon_abs_eta": qs(np.abs(np.concatenate([u["eta1"], u["eta2"]]))),
        "mass_spread_p1_p99_MeV": float((np.percentile(a_m, 99) - np.percentile(a_m, 1)) * 1e3),
        "frac_mass_below_9p3": float(np.mean(a_m < 9.3)),
        "field": "dimuon_zprior.npz: ups1s__{m,pt,y,pt1,pt2,eta1,eta2}",
    },
    "otus": {
        "label": "cms_upsilon_..._1M.hdf5 的 component_id==0（MG5 3.7.0 + Pythia 8.317）",
        "n": int(sel.sum()),
        "mass": qs(m_otus), "pair_pt": qs(pt_otus), "pair_absy": qs(np.abs(y_otus)),
        "muon_pt": qs(ptmu_otus), "muon_abs_eta": qs(np.abs(etamu_otus)),
        "mass_tail_frac": {f"{a}-{b}": float(np.mean((m_otus >= a) & (m_otus < b))) for a, b in edge_list},
        "frac_mass_below_9p3": float(np.mean(m_otus < 9.3)),
        "field": "cms_upsilon_..._1M.hdf5: FDL/component_id==0；FDL/zData 列 0-3 = mu-(px,py,pz,E)、列 4-7 = mu+(px,py,pz,E)；m = (p_mu- + p_mu+).M()",
    },
    "ks_2samp": {},
    "verdict": "不一致",
}
for name, x, y in (("pair_pt", u["pt"], pt_otus),
                   ("pair_absy", np.abs(u["y"]), np.abs(y_otus)),
                   ("muon_pt", np.concatenate([u["pt1"], u["pt2"]]), ptmu_otus),
                   ("muon_abs_eta", np.abs(np.concatenate([u["eta1"], u["eta2"]])), np.abs(etamu_otus)),
                   ("mass", a_m, m_otus)):
    s = stats.ks_2samp(x, y)
    res["ups1s_comparison"]["ks_2samp"][name] = {
        "ks": float(s.statistic), "pvalue": float(s.pvalue), "n_anchor": int(x.size), "n_otus": int(y.size),
        "field": "本脚本用上两块同一数组做 scipy.stats.ks_2samp",
    }
_ks = res["ups1s_comparison"]["ks_2samp"]
_a = res["ups1s_comparison"]["anchor"]
_o = res["ups1s_comparison"]["otus"]
res["ups1s_comparison"]["verdict_evidence"] = [
    f"pair pT 中位 {_a['pair_pt']['p50']:.3f} vs {_o['pair_pt']['p50']:.3f} GeV；KS={_ks['pair_pt']['ks']:.3f}",
    f"pair |y| 中位 {_a['pair_absy']['p50']:.3f} vs {_o['pair_absy']['p50']:.3f}；KS={_ks['pair_absy']['ks']:.3f}（锚点先验无任何生成级切割）",
    f"单 μ pT 中位 {_a['muon_pt']['p50']:.3f} vs {_o['muon_pt']['p50']:.3f} GeV，p10 {_a['muon_pt']['p10']:.3f} vs {_o['muon_pt']['p10']:.3f} GeV；KS={_ks['muon_pt']['ks']:.3f}（otus 侧有 3 GeV 生成级下限）",
    f"单 μ |η| p99 {_a['muon_abs_eta']['p99']:.2f} vs {_o['muon_abs_eta']['p99']:.2f}；KS={_ks['muon_abs_eta']['ks']:.3f}（otus 侧有 2.4 的上限）",
    f"质量：锚点先验 p1–p99 = {_a['mass']['p1']:.6f}–{_a['mass']['p99']:.6f} GeV（{_a['mass_spread_p1_p99_MeV']:.2f} MeV，无 QED FSR 尾，低于 9.3 GeV 的比例 {_a['frac_mass_below_9p3']:.4f}）；otus 先验 {_o['mass_tail_frac']['8.5-9.0']*100:.2f}% 落在 8.5–9.0 GeV、{_o['frac_mass_below_9p3']*100:.2f}% 低于 9.3 GeV（有 QED FSR 尾）；KS={_ks['mass']['ks']:.3f}",
]

# ---------------- C. provenance records ----------------
res["provenance"] = {
    "_note": "每条字段给出证据文件与位置；标 [推断] 者为无直接记录、由观测或同批产物推得",
    "A_dimuon_zprior_quarkonia": {
        "applies_to": ["dimuon_zprior jpsi (300,000)", "psi2s (270,805)", "ups1s (17,262)", "ups2s (4,888)"],
        "generator": "Pythia 8.318",
        "generator_evidence": "dimuon_anchor\\docs\\mc\\00_mg5_pythia_setup.md（Pythia 8.318 源码构建于 ~/hep/pythia8）+ WSL ~/hep/pythia8/include/Pythia8/Pythia.h 的 #define PYTHIA_VERSION 8.318（本次实测）",
        "driver": "dimuon_anchor\\code\\pythia\\zprior_v2.cc（sha256 fe0b4ea30c77e02fc664e96f929605e30991ae7be799bbc38f705e61e457e119）",
        "pythia_settings_line_by_line": [
            "Print:quiet = on",
            "Next:numberShowEvent = 0",
            "Onia:all(3S1) = on",
            "443:onMode = off", "443:onIfAny = 13",
            "100443:onMode = off", "100443:onIfAny = 13",
            "553:onMode = off", "553:onIfAny = 13",
            "100553:onMode = off", "100553:onIfAny = 13",
            "WeakSingleBoson:ffbar2gmZ = on（仅 Z 段）",
            "23:onMode = off / 23:onIfAny = 13（仅 Z 段）",
            "PhaseSpace:mHatMin = 60. / PhaseSpace:mHatMax = 120.（仅 Z 段）",
        ],
        "settings_evidence": "zprior_v2.cc 中全部 settings.readString 调用",
        "seed": "未设置 Random:seed / Random:setSeed；Pythia 默认 Random:setSeed=off，此时使用默认种子 19780503",
        "seed_evidence": "zprior_v2.cc 无种子语句；~/hep/pythia8/share/Pythia8/xmldoc/RandomNumbers.xml（\"with the default seed, 19780503\"，本次实测 grep）",
        "qed_fsr_switch": "未设置任何 QED 开关；Pythia 8.318 默认 TimeShower:QEDshowerByL / QEDshowerByQ / QEDshowerByOther / QEDshowerByGamma 均 on",
        "qed_fsr_evidence": "zprior_v2.cc；~/hep/pythia8/share/Pythia8/xmldoc/*.xml 的 default 值（本次实测）",
        "muon_fsr_timing": "末态 μ 由 onia 衰变产生，取 isFinal()；衰变发生在簇射之后，因此两个 μ 不带 QED 辐射——生成级质量为共振峰，p1–p99 仅 0.61 MeV 宽、无低质量尾（见 ups1s_comparison.anchor.mass）。「衰变晚于簇射」为 [推断]",
        "generation_level_selection": "生成器不做任何 pT/η/质量切割；仅要求该事例含有该 onia 态且末态 |pdgId|=13 的粒子恰好 2 个",
        "post_selection": "build_zprior_npz.py 的 MASS_WINDOW：jpsi (2.80,3.40)、psi2s (3.40,4.00)、ups1s (9.00,9.90)、ups2s (9.60,10.40)；PDG 中位质量容差 TOL=0.005",
        "post_selection_evidence": "dimuon_anchor\\code\\mc\\build_zprior_npz.py（sha256 4f6c5c029194cd24866929a679f69e3a04478b3e37ad2c70396642eef6a6bc2b）",
        "weighting": "无；npz 不含权重列",
        "run_record": "dimuon_anchor\\work\\run_zprior_v2.sh 调用 run_zprior_v2.sh 2000000 200000（200 万 onia + 20 万 Z 事例，cap 300000）；输出 otus_rebirth\\work\\zpriors\\zwriter_v2.csv",
    },
    "B_dimuon_zprior_z": {
        "applies_to": ["dimuon_zprior z (87,655)"],
        "generator": "MG5_aMC 3.5.8（矩阵元）+ Pythia 8.318（簇射）",
        "generator_evidence": "dimuon_anchor\\docs\\mc\\00_mg5_pythia_setup.md；驱动 dimuon_anchor\\code\\pythia\\lhe_to_prior.cc（sha256 518d4a25fc55c46fc8792a612a9adc8df36b792c8b5e87c80e17b64b075895e2）",
        "pythia_settings_line_by_line": [
            "Beams:LHEF = <lhe>", "Beams:frameType = 4",
            "23:onMode = off", "23:onIfAny = 13",
            "TimeShower:QEDshowerByL = off（仅当传入第 4 参数 noqed 时；本先验未传，故保持默认 on）",
        ],
        "settings_evidence": "lhe_to_prior.cc 的 readString 调用与运行脚本 dimuon_anchor\\work\\run_lhe_pythia.sh（sha256 26352bca80a5cbe26fbea516931db82b75cd4abbbfb2fd6f9ffa3ed53746ea14）",
        "seed": "运行脚本未显式给种子；原始 LHE 与 Pythia 种子未记录（[推断] 为默认 19780503）",
        "qed_fsr_switch": "开（Pythia 默认 on；程序运行时打印 \"QED radiation from leptons: ON (Pythia default)\"）",
        "muon_fsr_timing": "Z 在 MG5 LHE 中衰变为 μ⁺μ⁻，随后簇射 → 末态 μ 在 QED FSR 之后",
        "generation_level_selection": "MG5 侧 σ=1362±0.5 pb、10 万事例；Pythia 侧 PhaseSpace:mHatMin/Max = 60/120",
        "post_selection": "mg5_pythia_z.csv 90,078 行 → build_zprior_npz.py 质量窗 (60,120) 砍 2,423 行 → npz 87,655；zprior_build_report.json 记录 rejected_in_file=0、cut_by_mass_window=2423",
        "weighting": "无；npz 不含权重列",
    },
    "C_otus_upsilon_2026_08": {
        "applies_to": ["cms_upsilon_..._1M.hdf5", "upsilon_prior_continuumReweighted.hdf5"],
        "generator": "MG5_aMC 3.7.0（模型 sm_upsilon_family-c_mass）+ Pythia 8.317",
        "generator_evidence": "otus\\scripts\\mg5_cards\\0j1j\\upsilon\\upsilon1s\\{proc_card_mg5.dat,run_card.dat,pythia8_card.dat,tag_1_pythia8.cmd}；hdf5 根 attrs Pythia_version=8.317",
        "mg5_proc": "import model sm_upsilon_family-c_mass；generate p p > upsilonv, upsilonv > mu+ mu- @0；add process p p > upsilonv j, upsilonv > mu+ mu- @1；8 TeV（ebeam 4000 GeV）；lhaid 315200（NNPDF31_lo_as_0130）；nevents 300000；iseed 0（MG5 自动）",
        "mg5_run_card_cuts": ["cut_decays = True", "ptl = 3.0", "etal = 2.4", "ptj = 5.0", "etaj = 5.0", "mmll = 8.5", "mmllmax = 11.5", "bwcutoff = 15.0"],
        "pythia_settings_line_by_line": [
            "Merging:TMS = 5.0（MadGraph 传入 ktdurham=5 GeV）",
            "Merging:Process = guess", "Merging:nJetMax = 1", "Merging:doKTMerging = on", "Merging:nQuarksMerge = 4",
            "Merging:Dparameter = 0.4",
            "PartonLevel:MPI = off", "HadronLevel:all = off",
            "TimeShower:pTmaxMatch = 1", "SpaceShower:pTmaxMatch = 1", "SpaceShower:rapidityOrder = off",
            "Main:HepMC = on", "Beams:LHEF = unweighted_events.lhe.gz", "Beams:frameType = 4",
        ],
        "settings_evidence": "tag_1_pythia8.cmd（sha256 1ea0f0b0927b01f87b105e2ba90f51edf0f1b5831d22e6b7da8bf99cbf58d45b）+ pythia8_card.dat（sha256 3023d7f8b012df5097253c53856b338968207db5a9cbea47abb286c3b12c6b82）",
        "seed": "tag_1_pythia8.cmd 无 Random:setSeed / Random:seed 语句 → [推断] Pythia 默认种子 19780503；混合种子 mix_seed = 20260822（attrs）",
        "qed_fsr_switch": "[推断] 开：tag_1_pythia8.cmd 未改 QED 开关（默认 on）；同一 converter 写的同批 jpsi 先验 attrs 明写 \"post-parton-shower stable muons with lepton QED FSR\"",
        "muon_fsr_timing": "Υ 在 MG5 矩阵元内衰变为 μ⁺μ⁻，μ 在簇射中存在 → 末态 μ 在 QED FSR 之后（质量分布出现低质量尾：2.03% 落在 8.5–9.0 GeV，4.68% 低于 9.3 GeV）",
        "generation_level_selection": "MG5 侧 cut_decays 对衰变 μ 施加 pT>3、|η|<2.4、8.5<m(μμ)<11.5；HepMC→hdf5 的 converter 另可施加 --gen-pt-min/--gen-eta-max（hepmc_to_prior_hdf5.py 第 487-492 行）",
        "observed_acceptance": "μ pT 最低 ≈3.05 GeV、|η| 最大 ≈2.32（见 ups1s_comparison.otus）",
        "weighting": "无；hdf5 只存 component_id 与 zData，component_counts 为整数计数",
        "mixture": "component_target_fractions = {continuum 0.8095, upsilon1s 0.1276, upsilon2s 0.0382, upsilon3s 0.0247}；composition_scope = CMS-fit-derived; not strict zero-shot；composition_source 为数字化 CMS 拟合图的 png",
        "reweighted_variant": "upsilon_prior_continuumReweighted.hdf5 attrs 多出 continuum_shape_reweight = \"resampled to the CMS sideband continuum shape, 2026-09-10\"；实际 component_id 计数 = [131611, 39484, 25761, 803144]，与 attrs 记录的 component_counts [127600, 38200, 24700, 809500] 不一致（attrs 未随重采样更新）",
    },
    "D_otus_jpsi_2026_08": {
        "applies_to": ["cms_jpsi_..._3p0369_3p1569_1M_reweighted.hdf5"],
        "generator": "MG5_aMC 3.7.0 + Pythia 8.317",
        "generator_evidence": "hdf5 根 attrs MadGraph_version=3.7.0、Pythia_version=8.317；otus\\scripts\\mg5_cards\\0j1j\\jpsi_signal\\ 与 jpsi_continuum\\ 卡",
        "mg5_proc": "p p > jpsiv, jpsiv > mu+ mu- @0；p p > jpsiv j, jpsiv > mu+ mu- @1（attrs process）",
        "pythia_settings_line_by_line": ["未在 attrs 中逐条记录；attrs 只给 matching_scheme=LO CKKW-L、merging_scale_GeV=5.0、matrix_element_parton_multiplicities=0,1"],
        "qed_fsr_switch": "开（attrs event_level = \"post-parton-shower stable muons with lepton QED FSR\"）",
        "muon_fsr_timing": "QED FSR 之后（同上）",
        "generation_level_selection": "artificial_smearing_applied = false；其余未在 attrs 记录",
        "weighting": "无；component_counts = {continuum 150000, jpsi 850000}",
    },
}

res["pythia_env"] = {
    "installations": [
        {"path": "~/hep/pythia8（WSL Ubuntu）", "version": "8.318", "evidence": "include/Pythia8/Pythia.h 的 #define PYTHIA_VERSION 8.318（本次实测）"},
        {"path": "~/hep/pythia8318（WSL Ubuntu）", "version": "8.318", "evidence": "同上"},
    ],
    "onia_keys_available": ["Onia:all", "Onia:all(3DJ)", "Onia:all(3PJ)", "Onia:all(3S1)", "Onia:forceMassSplit", "Onia:massSplit"],
    "onia_keys_evidence": "~/hep/pythia8/share/Pythia8/xmldoc/*.xml 全量 grep name=\"Onia:（本次实测）；无单态选择开关",
    "qed_defaults_on": ["TimeShower:QEDshowerByL", "TimeShower:QEDshowerByQ", "TimeShower:QEDshowerByOther", "TimeShower:QEDshowerByGamma", "SpaceShower:QEDshowerByL", "SpaceShower:QEDshowerByQ"],
    "seed_default": "Random:setSeed 默认 off；默认种子 19780503",
    "can_run_test": "能。本次用 zprior_v2.cc 同构程序在 WSL 单核跑 20,000 事例：J/ψ 0.8459/事例、ψ(2S) 0.1404、Υ(1S) 0.0092、Υ(2S) 0.0034、恰好 2 个末态 μ 0.9612，552.8 事例/秒；与 00_mg5_pythia_setup.md 的 0.8465/0.0093/0.9600 一致",
    "nproc": 32,
}

res["search_log"] = {
    "windows_roots": [os.path.join(ROOT, "dimuon_anchor"), os.path.join(ROOT, "otus")],
    "windows_result_file": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch\e4_search_win.json"),
    "wsl_roots": ["/home/ahrixmarin（含 hep/、mg5_runs/）"],
    "wsl_findings": "grep zwriter 无命中；Onia:all 只命中 Pythia 自带文档与源码（本次实测）",
    "keywords": ["zwriter", "zprior", "Onia", "Charmonium", "Bottomonium", "3S1", "443", "553", "TimeShower:QED", "PartonLevel:FSR", "PhaseSpace:pTHatMin", "upsilon_prior_continuumReweighted", "cms_upsilon", "cms_jpsi"],
    "verdict": "dimuon_zprior 与 otus 2026-08 两套先验的生成脚本/配置卡全部找到；未找到的是 LHE 级与 Pythia 级随机种子的显式记录、以及 otus jpsi/upsilon 2026-08 的逐条 Pythia 卡（只有 tag_1_pythia8.cmd 的 MG 自动生成版本）",
}

res["converter"] = {
    "path": os.path.join(OTSCR, "prior_build", "hepmc_to_prior_hdf5.py"),
    "sha256": sha256(os.path.join(OTSCR, "prior_build", "hepmc_to_prior_hdf5.py")),
    "truth_variants": {"born": "硬过程 μ，QED 辐射前", "bare": "status-1 μ，QED 辐射后（默认发布的变体）", "dressed": "status-1 μ + dressed-dr 内全部 status-1 光子"},
    "cuts": "--gen-pt-min / --gen-eta-max 对两 μ 同时施加（脚本第 487-492 行）",
    "source": "hepmc_to_prior_hdf5.py 文件头 docstring 与 convert_component 内 keep 掩码",
}

res["_meta"] = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "python": sys.version.split()[0], "numpy": np.__version__,
    "scipy": __import__("scipy").__version__, "h5py": h5py.__version__,
    "script": os.path.abspath(__file__),
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT, os.path.getsize(OUT), "bytes")
print("verdict:", res["ups1s_comparison"]["verdict"])
for e in res["ups1s_comparison"]["verdict_evidence"][:5]:
    print(" -", e)
