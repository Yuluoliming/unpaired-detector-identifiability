# -*- coding: utf-8 -*-
"""ZCT1 driver -- how many simulated Z -> mu mu pairs the full simulation holds, by split and by cell.

Run only as: "<PY>" -B "<OUT>\\zct1.py" --step <S1 | count | S5>
The forecasts FSH1 and FSH2 used 385,185 pairs: the val split, six cells, at most 100,000 pairs per cell,
events with exactly two muons.  This task builds the pairs of all three splits with the same selection and
counts them without the cap.  S1 proves the selection on the val split against the existing pair file.
"""
import glob
import os
import sys

import numpy as np

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

P_SRC = os.path.join(ROOT, "src", "otus_fastsim")
P_SIM = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")
P_CZ = os.path.join(ROOT, "studies", "otus_fastsim", "closure", "cz_pseudo_val.npz")
P_DZ = os.path.join(ROOT, "_audit", "FND5p", "S2_z.json")
P_INPUTS = (
    ("CALIBER", os.path.join(P_SRC, "caliber.py"), "576434c58ac85e0c0018b7a7f88e6111f88e6d93c8010292504facacc62cefd0"),
    ("CELLPY", os.path.join(P_SRC, "anchors", "cells.py"),
     "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc"),
    ("CZ", P_CZ, "30121b7cdedf2fabd26f31b75a8fd4fc2b684e0243194d9af5a4e11538bde327"),
    ("SIM", os.path.join(P_SIM, "manifest.json"), "85e623cde8d5ea22e0433d28fcaed90d469db259c26255d58fff32e2877eb323"),
    ("DZ", P_DZ, "e98a453409becc226c8258d29dc619e4d6b2c0aac22717551f0df3fc51f2f109"),
)

TASK = T.Task("ZCT1", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_S2 = TASK.path("S2_counts.json")

# ----------------------------------------------------------------------------- frozen choices
SPLITS = (("train", 0), ("val", 1), ("test", 2))
CELLS = (4, 8, 9, 13, 14, 19)           # the six cells of the forecasts
CAP_PER_CELL = 100000                   # the cap of the forecasts (reproduced in S1 only)
N_CZ, N_WORLD, N_WORLD_N2 = 488819, 438168, 385185
ROWS_BY_SPLIT = {"train": 11533076, "val": 1441805, "test": 1446164}
M_MU = 0.1056583755
RANGE, WINDOW = (70.0, 110.0), (81.0, 101.0)
KEEP = ("event_index", "muon_index", "split", "nMuon", "gen_pt", "gen_eta", "gen_charge",
        "reco_pt", "reco_eta", "reco_phi", "reco_charge")
STACK = {}


def stack():
    if not STACK:
        sha = {row[0]: row[2] for row in P_INPUTS}
        path = {row[0]: row[1] for row in P_INPUTS}
        STACK["caliber"] = T.load_frozen("caliber_mod", path["CALIBER"], sha["CALIBER"])
        STACK["grid"] = T.load_frozen("cells_mod", path["CELLPY"], sha["CELLPY"])
    return STACK


def good_mask(rows):
    """The muon selection of the existing pair file: matched (dR < 0.01, pass_dxy), in acceptance, charged."""
    matched = stack()["caliber"].mask_from_mapping(rows, "Bprime")
    in_acc = (rows["reco_pt"] > 3.5) & (np.abs(rows["reco_eta"]) < 2.4)
    return matched & in_acc & (rows["reco_charge"] != 0)


def pairs_of(rows):
    """Pairs from rows of good muons: events with exactly two good muons, ordered by muon_index,
    opposite reconstructed charge.  Returns (index of muon 1, index of muon 2) into rows, by event_index."""
    ev = rows["event_index"].astype(np.int64)
    order = np.lexsort((rows["muon_index"].astype(np.int64), ev))
    ev_s = ev[order]
    first = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1]])
    count = np.diff(np.r_[first, ev_s.size])
    a = order[first[count == 2]]
    b = order[first[count == 2] + 1]
    opposite = rows["reco_charge"][a].astype(np.int64) * rows["reco_charge"][b].astype(np.int64) < 0
    return a[opposite], b[opposite]


def mass(rows, a, b):
    """Invariant mass of the reconstructed pair."""
    def vec(i):
        pt, eta, phi = rows["reco_pt"][i], rows["reco_eta"][i], rows["reco_phi"][i]
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        return px, py, pz, np.sqrt(px * px + py * py + pz * pz + M_MU * M_MU)
    xa, ya, za, ea = vec(a)
    xb, yb, zb, eb = vec(b)
    m2 = (ea + eb) ** 2 - (xa + xb) ** 2 - (ya + yb) ** 2 - (za + zb) ** 2
    return np.sqrt(np.clip(m2, 0.0, None))


def cell_of(rows, a, b):
    """Cell of each pair from the generated pT and eta of its two muons (-1 outside the grid)."""
    return np.asarray(stack()["grid"].assign(rows["gen_pt"][a], rows["gen_eta"][a],
                                              rows["gen_pt"][b], rows["gen_eta"][b])["cell"], dtype=np.int64)


def shard_paths():
    parts = sorted(glob.glob(os.path.join(P_SIM, "part-*.npz")))
    if len(parts) != 8:
        raise RuntimeError("expected 8 shards, found {}".format(len(parts)))
    return parts


def load_good():
    """Good muons of all shards (columns KEEP), and the number of rows and events of each split."""
    keep = {k: [] for k in KEEP}
    n_rows = {name: 0 for name, _ in SPLITS}
    events = {name: [] for name, _ in SPLITS}
    for p in shard_paths():
        with np.load(p) as z:
            rows = {k: z[k] for k in KEEP + ("dR", "pass_dxy")}
        for name, code in SPLITS:
            sel = rows["split"] == code
            n_rows[name] += int(np.count_nonzero(sel))
            events[name].append(np.unique(rows["event_index"][sel]))
        g = good_mask(rows)
        for k in KEEP:
            keep[k].append(rows[k][g])
    good = {k: np.concatenate(v) for k, v in keep.items()}
    n_events = {name: int(np.unique(np.concatenate(v)).size) for name, v in events.items()}
    return good, n_rows, n_events


def split_rows(good, code):
    sel = good["split"] == code
    return {k: v[sel] for k, v in good.items()}


def toy_check():
    """Hand-made rows with a known answer: two pairs, from events 1 and 5."""
    r = {"event_index": [3, 1, 1, 2, 2, 2, 3, 4, 4, 5, 5, 5],
         "muon_index":  [0, 1, 0, 0, 1, 2, 1, 0, 1, 2, 0, 1],
         "reco_charge": [1, -1, 1, 1, -1, 1, 1, 1, -1, -1, 1, 1],
         "dR":          [.001, .001, .001, .001, .001, .001, .001, .001, .02, .001, .001, .03],
         "reco_pt":     [30.0, 40.0, 41.0, 30, 30, 30, 30, 30, 30, 50.0, 51.0, 30],
         "gen_pt":      [30.0, 40.5, 41.5, 30, 30, 30, 30, 30, 30, 50.5, 51.5, 30]}
    n = len(r["event_index"])
    rows = {k: np.asarray(v) for k, v in r.items()}
    rows.update({"pass_dxy": np.ones(n, dtype=np.uint8), "reco_eta": np.zeros(n)})
    g = good_mask(rows)
    rows = {k: v[g] for k, v in rows.items()}
    a, b = pairs_of(rows)
    got = {"n_good": int(np.count_nonzero(g)), "event": rows["event_index"][a].tolist(),
           "gen_pt1": rows["gen_pt"][a].tolist(), "gen_pt2": rows["gen_pt"][b].tolist()}
    want = {"n_good": 10, "event": [1, 5], "gen_pt1": [41.5, 51.5], "gen_pt2": [40.5, 50.5]}
    return {"got": got, "want": want, "pass": bool(got == want)}


def val_check(good):
    """The val split reproduces the existing pair file and the pair counts of the forecasts."""
    rows = split_rows(good, 1)
    a, b = pairs_of(rows)
    with np.load(P_CZ) as z:
        cz = {k: z[k] for k in ("event_id", "gen_pt1", "gen_pt2", "gen_eta1", "reco_q1", "reco_pt2")}
    same = bool(a.size == cz["event_id"].size)
    if same:
        same = bool(np.array_equal(rows["event_index"][a], cz["event_id"])
                    and np.array_equal(rows["gen_pt"][a], cz["gen_pt1"])
                    and np.array_equal(rows["gen_pt"][b], cz["gen_pt2"])
                    and np.array_equal(rows["gen_eta"][a], cz["gen_eta1"])
                    and np.array_equal(rows["reco_charge"][a].astype(np.int8), cz["reco_q1"])
                    and np.array_equal(rows["reco_pt"][b], cz["reco_pt2"]))
    cell = cell_of(rows, a, b)
    keep = np.zeros(cell.size, dtype=bool)
    for c in CELLS:
        keep[np.flatnonzero(cell == c)[:CAP_PER_CELL]] = True
    n2 = rows["nMuon"][a] == 2
    out = {"n_pairs": int(a.size), "arrays_identical": same, "n_capped": int(np.count_nonzero(keep)),
           "n_capped_two_muons": int(np.count_nonzero(keep & n2)),
           "want": {"n_pairs": N_CZ, "n_capped": N_WORLD, "n_capped_two_muons": N_WORLD_N2}}
    out["pass"] = bool(same and out["n_pairs"] == N_CZ and out["n_capped"] == N_WORLD
                       and out["n_capped_two_muons"] == N_WORLD_N2)
    return out


def run_s1():
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "inputs": T.check_inputs(P_INPUTS)}
    manifest = T.load_json(os.path.join(P_SIM, "manifest.json"))
    want = {s["file"]: s["sha256"] for s in manifest["shards"]}
    got = {os.path.basename(p): T.sha256_file(p) for p in shard_paths()}
    out["K0"] = {"pass": bool(out["inputs"]["pass"])}
    out["K1"] = toy_check()
    out["K2"] = {"n_shards": len(got), "pass": bool(got == want)}
    good, n_rows, n_events = load_good()
    out["K3"] = {"n_rows": n_rows, "want": ROWS_BY_SPLIT, "pass": bool(n_rows == ROWS_BY_SPLIT)}
    out["K4"] = val_check(good)
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K0", "K1", "K2", "K3", "K4")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    T.write_json(P_S1, out)
    if not out["all_pass"]:
        raise RuntimeError("S1: {}".format(out["criteria"]))
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def count_split(rows):
    a, b = pairs_of(rows)
    cell, m, n2 = cell_of(rows, a, b), mass(rows, a, b), rows["nMuon"][a] == 2
    in_range = (m > RANGE[0]) & (m < RANGE[1])
    in_window = (m > WINDOW[0]) & (m < WINDOW[1])
    six = np.isin(cell, CELLS)
    out = {"n_pairs": int(a.size), "n_pairs_six_cells": int(np.count_nonzero(six)),
           "n_pairs_six_cells_two_muons": int(np.count_nonzero(six & n2)),
           "n_pairs_six_cells_two_muons_in_range": int(np.count_nonzero(six & n2 & in_range)), "cells": {}}
    for c in CELLS:
        k = cell == c
        out["cells"][str(c)] = {"all": int(np.count_nonzero(k)), "two_muons": int(np.count_nonzero(k & n2)),
                                "two_muons_in_range": int(np.count_nonzero(k & n2 & in_range)),
                                "two_muons_in_window": int(np.count_nonzero(k & n2 & in_window))}
    return out


def run_count():
    TASK.freeze_check(P_S1)
    good, n_rows, n_events = load_good()
    data = T.need(T.load_json(P_DZ), "data", "cell_class_counts")
    out = {"step": "count", "selection": "matched (dR < 0.01, pass_dxy), reco pT > 3.5, |reco eta| < 2.4, charged; "
           "exactly two such muons in the event; opposite reconstructed charge; cell from generated pT and eta; "
           "no cap per cell", "mass_range": list(RANGE), "mass_window": list(WINDOW), "cells": list(CELLS),
           "splits": {}, "data_two_muons": {str(c): int(data[str(c)]["N2"]) for c in CELLS}}
    for name, code in SPLITS:
        res = count_split(split_rows(good, code))
        res.update({"n_rows": n_rows[name], "n_events": n_events[name]})
        out["splits"][name] = res
    key = "n_pairs_six_cells_two_muons"
    out["total_six_cells_two_muons"] = {
        "val": out["splits"]["val"][key], "val_and_test": out["splits"]["val"][key] + out["splits"]["test"][key],
        "all_splits": sum(out["splits"][n][key] for n, _ in SPLITS), "used_by_the_forecasts": N_WORLD_N2,
        "data": int(sum(out["data_two_muons"].values()))}
    T.write_json(P_S2, out)
    t = out["total_six_cells_two_muons"]
    return {"json": P_S2, "summary": "六个区域、恰好两个 μ 的对数：验证 {}，验证加测试 {}，三份合计 {}，数据 {}".format(
        t["val"], t["val_and_test"], t["all_splits"], t["data"])}


def run_s5():
    lines = ["ZCT1：S1 判据 {}".format(T.get(T.load_json(P_S1) if os.path.exists(P_S1) else None, "criteria"))]
    if os.path.exists(P_S2):
        j = T.load_json(P_S2)
        for name, _ in SPLITS:
            s = j["splits"][name]
            lines.append("{}：行 {}，事例 {}，对 {}，六个区域 {}，其中恰好两个 μ {}，再限质量 70 到 110 GeV {}".format(
                name, s["n_rows"], s["n_events"], s["n_pairs"], s["n_pairs_six_cells"],
                s["n_pairs_six_cells_two_muons"], s["n_pairs_six_cells_two_muons_in_range"]))
        t = j["total_six_cells_two_muons"]
        lines.append("六个区域、恰好两个 μ：预估用过 {}；验证 {}；验证加测试 {}；三份合计 {}；数据 {}".format(
            t["used_by_the_forecasts"], t["val"], t["val_and_test"], t["all_splits"], t["data"]))
        lines.append("各区域（三份合计 / 数据）：" + "；".join("{} {} / {}".format(
            c, sum(j["splits"][n]["cells"][str(c)]["two_muons"] for n, _ in SPLITS), j["data_two_muons"][str(c)])
            for c in CELLS))
    else:
        lines.append("计数：没有做")
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_S1, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "输入与八个分片的 sha256 相符；手造的十二行给出两对；三份的行数与清单相同；验证那一份重建出的对与现有文件逐个相同，"
          "加上限后是 438168 对，其中恰好两个 μ 的 385185 对",
    "count": "S2_counts.json 写出：三份各自的对数，六个区域分开，带与不带“恰好两个 μ”和质量范围",
    "S5": "ZCT1_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "count": run_count, "S5": run_s5}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
