# -*- coding: utf-8 -*-
"""Kit of DSREV1: write reference_counts.json (the counts of the existing outputs, in the layout the SPEC asks the implementer to write)
and reference_index.json (which existing file and which arrays each output file is compared with).  Reads existing JSON records only."""
import json, os, re
P = "C:/Users/AhrixMarin/Desktop/otus_program/probes"
HERE = os.path.dirname(os.path.abspath(__file__))
L = lambda p: json.load(open(p, encoding="utf-8"))
zw = {t: L("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm%s.json" % t) for t in "BC"}
dc = L(P + "/2026-12-03_displaced_charmonium/dc_extract.json")["files"]
A = {t: {"events": zw[t]["events"], "two_muons": zw[t]["two_muons"], "in_acceptance": zw[t]["in_acceptance"],
         "opposite_sign_in_acceptance": dc[t]["opposite_sign_in_acceptance"], "opposite_sign_60_120": zw[t]["opposite_sign_60_120"],
         "same_sign_60_120": zw[t]["same_sign_60_120"], "pairs": dc[t]["pairs"]} for t in "BC"}
g = L(P + "/2026-12-09_global_track_rule/gt_data_z.json")["pairs_read_opposite_same"]
Bc = {v[1:]: {"opposite_sign": g[v][0], "same_sign": g[v][1]} for v in g}
v6, ds = L(P + "/2026-12-03_network_step2_data/nd_data_vtx.json"), L(P + "/2026-12-03_decay_point_selection/ds_data.json")
Cc = {"pairs_read_in_the_J_range": v6["pairs_read_in_the_J_range"], "pairs_with_a_decay_point": v6["pairs_with_a_decay_point"],
      "pairs_per_variant": dict({k[1:]: n for k, n in v6["pairs_per_variant"].items()}, rule=ds["pairs_in_the_read_range"]["_rule"]),
      "valid_not_ok_in_stored_wide_window": ds["KS2"]["pairs_kept_by_the_rule_only_in_the_wide_window"]}
log = open(P + "/2026-12-09_global_track_rule/gt_pass.log", encoding="utf-8").readline()
nums = [int(x) for x in re.findall(r"(\d+)", log)[:2]]                     # 'simulation: opposite-charge pairs of two-muon events N, generated mass in 60-120 and charges matched M'
n_opp, n_sel = [int(x) for x in re.findall(r"events (\d+), generated mass in 60-120 and charges matched (\d+)", log)[0]]
assert n_sel == L(P + "/2026-12-09_global_track_rule/gt_pass.json")["simulation"]["pairs"]
Dc = {"opposite_charge_pairs_of_two_row_events": n_opp, "pairs_selected": n_sel,
      "event_indices_present_in_two_consecutive_parts": L("D:/otus_program_data/dsrev1_ref/derived_counts.json")["event_indices_present_in_two_consecutive_parts"]}
json.dump({"A_counts.json": A, "B_counts.json": Bc, "C_counts.json": Cc, "D_counts.json": Dc}, open(HERE + "/reference_counts.json", "w", encoding="utf-8"), indent=1)

ND, Z9, DX, PC = P + "/2026-12-03_network_step2_data/", P + "/2026-12-09_global_track_rule/", "D:/otus_program_data/dimuon_dxy_v1/", "D:/otus_program_data/probe_cache/z_wing_2026-12-09/"
A1 = ["m", "os", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "q1", "q2", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "dz1", "dz2", "iso1", "iso2", "met", "met_phi", "npvs", "run", "entry"]
A2 = ["m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "dz1", "dz2", "dzErr1", "dzErr2", "run", "entry"]
idx = []
for t in "BC":
    idx.append({"output": "A_pairs_dm%s.npz" % t, "reference": PC + "pairs_dm%s.npz" % t, "kind": "table", "key": "entry", "arrays": A1})
    for r in ("charm", "upsilon", "z"):
        idx.append({"output": "A_dxy_%s_%s.npz" % (r, t), "reference": DX + "%s_%s.npz" % (r, t), "kind": "table", "key": "entry", "arrays": A2})
S = ["os", "ss", "band"]
idx.append({"output": "B_Z_same.npz", "reference": "D:/otus_program_data/dsrev1_ref/Z_same_entryfold.npz", "kind": "sums", "arrays": S,
            "note": "made by make_same_reference.py with the existing code's own helpers (folds = entry mod 10)"})
idx.append({"output": "B_Z_same.npz", "reference": ND + "nd_data_Z.npz", "kind": "sums_foldsum", "arrays": S, "cross": True,
            "note": "the existing nd_data_Z.npz has another fold rule (event_id of the older pair files): only the sums over the folds are comparable; informational"})
idx.append({"output": "B_Z_glob.npz", "reference": ND + "nd_data_Z_glob.npz", "kind": "sums", "arrays": S})
idx.append({"output": "B_Z_globdxy.npz", "reference": ND + "nd_data_Z_globdxy.npz", "kind": "sums", "arrays": S})
for v in ("same", "drop", "vtx", "vtxdrop", "rule"):
    idx.append({"output": "C_J_%s.npz" % v, "reference": ND + "nd_data_J_%s.npz" % v, "kind": "sums", "arrays": ["os", "band"]})
idx.append({"output": "D_gt_pass_map.npz", "reference": Z9 + "gt_pass_map.npz", "kind": "map", "arrays": ["p", "n_all", "n_ok", "level", "eta_edges", "pt_edges"]})
for f in ("A_counts.json", "B_counts.json", "C_counts.json", "D_counts.json"):
    idx.append({"output": f, "reference": "reference_counts.json#" + f, "kind": "json"})
json.dump(idx, open(HERE + "/reference_index.json", "w", encoding="utf-8"), indent=1)
print(json.dumps({"A_counts.json": A, "B_counts.json": Bc, "C_counts.json": Cc, "D_counts.json": Dc})[:1500])
