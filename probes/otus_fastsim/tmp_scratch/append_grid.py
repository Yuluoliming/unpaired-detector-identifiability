import json, glob, os

RAW = r"D:\otus_program_data\otus_fastsim\data_inventory\raw"
MD = r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory\local_datasets.md"

rows = []
for p in sorted(glob.glob(os.path.join(RAW, "D1_cells_*.json"))):
    d = json.load(open(p, encoding="utf-8"))
    name = os.path.basename(p)[len("D1_cells_"):-len(".json")]
    if d.get("status") == "BLOCKED":
        rows.append((name, d.get("reason", ""), None))
        continue
    n_in = sum(map(sum, d["counts"]))
    rows.append((name, "", (d, n_in)))

order = ["delphes_pilot_pairs_jpsi", "delphes_pilot_pairs_upsilon1s", "delphes_pilot_pairs_z",
         "delphes_pilot_pairs_misspec_jpsi", "delphes_pilot_pairs_misspec_z",
         "delphes_pilot_pairs_replay_jpsi", "delphes_pilot_pairs_replay_upsilon1s",
         "delphes_pilot_pairs_replay_z",
         "delphes_pairs_calib_jpsi", "delphes_pairs_calib_upsilon1s", "delphes_pairs_calib_z",
         "delphes_pairs_calib_misspec_jpsi", "delphes_pairs_calib_misspec_z",
         "DYJetsToLL_pairs_1m", "jpsi_reco"]
by = {r[0]: r for r in rows}
assert set(by) == set(order), (set(by) ^ set(order))

L = []
L.append("\n## 配对 gen-reco：μ 的 pT / |η| 范围与 D4 网格摘要\n")
L.append("由 `tmp\\compute_cells.py` 从 truth 四动量直接计算（`pT=hypot(px,py)`、`η=arcsinh(pz/pT)`，GeV）。")
L.append("逐格 4×5 整数矩阵、reco 侧与全行计数见 `raw/D1_cells_<dataset>.json`。")
L.append("")
L.append("| dataset | rows | truth μ 落格内 | pT<3.5 | pT≥200 | pT 范围 (GeV) | \\|η\\| 范围 |")
L.append("|---|---|---|---|---|---|---|")
for name in order:
    d, n_in = by[name][2]
    L.append("| `%s` | %s | %s | %s | %s | %.2f – %.2f | %.3f – %.3f |" % (
        name, format(d["n_rows"], ","), format(n_in, ","),
        format(d["underflow_pt"], ","), format(d["overflow_pt"], ","),
        d["pt_range"][0], d["pt_range"][1], d["abseta_range"][0], d["abseta_range"][1]))
L.append("")
L.append("口径：`counts` 只统计 `match_status==0`（gen 与 reco 双侧匹配成功）行的 truth μ；")
L.append("`DYJetsToLL_pairs_1m` 的 333,043(格内)+84(<3.5)+171(≥200)=333,298=2×166,649，与 h5 的 `counts.both` 闭合成 2 倍关系（每对 2 个 μ）。")
L.append("`jpsi_reco` 的 |η| 上限 6.922 来自其 `truth_eta` 生成端本身超出 2.4（17,603 个 μ ≥2.4），非计算伪影。")
L.append("")
L.append("网格边界：|η| ∈ {0, 0.6, 1.2, 1.8, 2.4}；pT ∈ {3.5, 5, 8, 15, 40, 200} GeV。")
L.append("")

with open(MD, "a", encoding="utf-8") as f:
    f.write("\n".join(L))

print("appended", len(L), "lines to", MD, "for", len(order), "datasets")
print("size", os.path.getsize(MD))
