# -*- coding: utf-8 -*-
"""JPN1 driver -- J/psi on data: are single-pair events with three or more muons still wider, and is their
peak still lower, than events with exactly two muons once the transverse momenta of the two muons are matched?

Run only as: "<PY>" -B "<OUT>\\jpn1.py" --step <S1 | smoke | S2 | S3>
Reads the opposite-sign pair table of the data (dimuon_pairs_v1), the frozen FND5p script (its J/psi
histogram, its classes and its fit-free width) and the FND5p result it has to reproduce.
Writes S1_checks.json, S2_smoke.json, S2_matched.json and the closing block next to itself.
"""
import glob
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

P_F5P = os.path.join(ROOT, "_audit", "FND5p", "fnd5p.py")
P_REF = os.path.join(ROOT, "_audit", "FND5p", "S3_jpsi.json")
P_PAIRS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1", "manifest.json")
P_CELLS = os.path.join(ROOT, "src", "otus_fastsim", "anchors", "cells.py")
SHA_F5P = "57765186048d057084323767a7700e84cbf11e8a6ec3e1b8023ec26f4d2b56fe"
P_INPUTS = (
    ("F5P", P_F5P, SHA_F5P),
    ("REF", P_REF, "0f9c3a4147c852b623e6d74bc2c2fd6193cc6645970b3beada640e1d971c93ef"),
    ("PAIRS", P_PAIRS, "fe3835f2966241a97bcdd182ce9f059cf9ba18127888adb5a1881f244b28937c"),
    ("CELLPY", P_CELLS, "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc"),
)

TASK = T.Task("JPN1", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
P_OUT = TASK.path("S2_matched.json")

# ----------------------------------------------------------------------------- the rule (frozen with this file)
CONF = 0.997                      # confidence level, two-sided (the level Ziqing chose for IDN-B4, 2026-11-19)
SIZE_W = 1.1                      # per cent: reference error of the resolution stretch kappa
M_JPSI = 3.0969                   # GeV
SIZE_MED = 7.0e-5 * M_JPSI        # GeV: reference error of the scale A times the J/psi mass
N_Q_MAX = 8                       # at most this many quantile bins of the harder muon's pt, and of the softer inside each
S_PER = 400.0                     # a cell gets n_q = floor(sqrt(reference records in the signal window / S_PER)), 2 .. N_Q_MAX
Q_CUT = 0.01                      # records outside the reference quantiles Q_CUT .. 1 - Q_CUT are not compared
S_MIN = 100.0                     # a stratum is used when both classes have at least this much signal in it
N_REP = 200                       # Poisson replicas of the histograms
SEED = 20261120
REF_CLASS, TEST_CLASS = "N2", "N3p1"
STACK = {}


def frozen():
    """The FND5p module and the cell grid, loaded once."""
    if not STACK:
        f5p = T.load_frozen("fnd5p_mod", P_F5P, SHA_F5P)
        STACK.update({"F": f5p, "grid": f5p.load_grid()})
    return STACK


def window(f5p):
    """Bin ranges of FND5p's J/psi histogram: left sideband, right sideband, signal window."""
    def i(a):
        return int(round((a - f5p.JLO) / f5p.JW))
    return (i(2.70), i(2.90)), (i(3.30), i(3.50)), (i(2.95), i(3.25))


def signal_rows(f5p, h):
    """Sideband-subtracted counts in the signal window for every row of h (K, JNB); the same background
    line as FND5p's sbw."""
    (l0, l1), (r0, r1), (s0, s1) = window(f5p)
    xc = f5p.JLO + f5p.JW * (np.arange(f5p.JNB) + 0.5)
    lever = float(((xc[s0:s1] - 2.80) / (3.40 - 2.80)).sum())
    bl, br = h[:, l0:l1].mean(axis=1), h[:, r0:r1].mean(axis=1)
    return h[:, s0:s1].sum(axis=1) - ((s1 - s0) * bl + (br - bl) * lever)


def width_peak(f5p, h):
    w, med, _, _ = f5p.sbw(h)
    return (float("nan"), float("nan")) if w is None else (float(w), float(med))


def compare(f5p, rr, rx, hr, hx, keep):
    """Test class against reference class.  rr, rx: (JNB,) histograms of all records of the two classes.
    hr, hx: (K, JNB) histograms of the K strata.  raw: rr against rx.  matched: the strata in keep only, the
    test class weighted so that its signal per stratum equals that of the reference class.
    Returns (rel_W raw [per cent], d_med raw [GeV], rel_W matched, d_med matched)."""
    wr, mr = width_peak(f5p, rr)
    wx, mx = width_peak(f5p, rx)
    sr, sx = signal_rows(f5p, hr[keep]), signal_rows(f5p, hx[keep])
    wgt = sr / np.where(sx > 0.0, sx, np.nan)
    wr2, mr2 = width_peak(f5p, hr[keep].sum(axis=0))
    wx2, mx2 = width_peak(f5p, np.nansum(wgt[:, None] * hx[keep], axis=0))
    return np.array([(wx / wr - 1.0) * 100.0, mx - mr, (wx2 / wr2 - 1.0) * 100.0, mx2 - mr2])


def verdict(x, sd, size):
    """same: the interval at level CONF lies inside +-size.  different: it excludes 0 and |x| > size."""
    if not (np.isfinite(x) and np.isfinite(sd)):
        return "undetermined"
    half = float(stats.norm.ppf(1.0 - (1.0 - CONF) / 2.0)) * sd
    if abs(x) > half and abs(x) > size:
        return "different"
    return "same" if abs(x) + half < size else "undetermined"


def measure(f5p, rr, rx, hr, hx, rng):
    """Central values, Poisson replicas and verdicts for one group of strata."""
    sr, sx = signal_rows(f5p, hr), signal_rows(f5p, hx)
    keep = (sr >= S_MIN) & (sx >= S_MIN)
    tot_r, tot_x = float(signal_rows(f5p, rr[None])[0]), float(signal_rows(f5p, rx[None])[0])
    out = {"n_strata": int(keep.size), "n_kept": int(keep.sum()), "signal_ref": tot_r, "signal_test": tot_x,
           "kept_frac_ref": float(sr[keep].sum() / tot_r) if tot_r > 0 else None,
           "kept_frac_test": float(sx[keep].sum() / tot_x) if tot_x > 0 else None}
    if int(keep.sum()) == 0:
        out["verdict_W"], out["verdict_med"] = "undetermined", "undetermined"
        return out

    def pois(h):
        return rng.poisson(h).astype(np.float64)
    cen = compare(f5p, rr, rx, hr, hx, keep)
    rep = np.array([compare(f5p, pois(rr), pois(rx), pois(hr), pois(hx), keep) for _ in range(N_REP)])
    sd = np.nanstd(rep, axis=0, ddof=1)
    for k, name in enumerate(("raw_rel_W", "raw_d_med", "rel_W", "d_med")):
        out[name], out["e_" + name] = float(cen[k]), float(sd[k])
    out["verdict_W"] = verdict(cen[2], sd[2], SIZE_W)
    out["verdict_med"] = verdict(cen[3], sd[3], SIZE_MED)
    return out


def n_q_for(n_ref):
    return int(np.clip(np.floor(np.sqrt(n_ref / S_PER)), 2, N_Q_MAX))


def strata_of(pt_hi, pt_lo, ref_sig, n_q):
    """Stratum 0 .. n_q^2 - 1 of every record, or -1 outside the common range.  Quantile bins of the harder
    muon's pt of the reference records in the signal window between their quantiles Q_CUT and 1 - Q_CUT,
    and inside each of them the same for the softer muon's pt."""
    qs = Q_CUT + (1.0 - 2.0 * Q_CUT) * np.arange(n_q + 1) / n_q
    e_hi = np.quantile(pt_hi[ref_sig], qs)
    k_hi = np.searchsorted(e_hi, pt_hi, side="right") - 1
    out = np.full(pt_hi.shape, -1, dtype=np.int64)
    for k in range(n_q):
        m = k_hi == k
        ref = ref_sig & m
        if int(ref.sum()) < 4 * n_q:
            continue
        e_lo = np.quantile(pt_lo[ref], qs)
        k_lo = np.searchsorted(e_lo, pt_lo[m], side="right") - 1
        out[m] = np.where((k_lo >= 0) & (k_lo < n_q), k * n_q + k_lo, -1)
    return out


def fill(st, bj, mask, n_bins):
    """(N_Q_MAX^2, n_bins) histogram of the records in mask that have a stratum; unused rows stay empty."""
    m = mask & (st >= 0)
    n_s = N_Q_MAX * N_Q_MAX
    return np.bincount(st[m] * n_bins + bj[m], minlength=n_s * n_bins).reshape(n_s, n_bins).astype(float)


def histograms(f5p, rec):
    """Per cell: the strata histograms H[class] (n_cells, N_Q_MAX^2, JNB), the histograms of all records
    R[class] (n_cells, JNB) for the reference and the test class, the cells and their n_q."""
    (_, _), (_, _), (s0, s1) = window(f5p)
    cells = [int(c) for c in f5p.ONIA]
    H = {c: np.zeros((len(cells), N_Q_MAX * N_Q_MAX, f5p.JNB)) for c in (REF_CLASS, TEST_CLASS)}
    nq = []
    R = {c: np.zeros((len(cells), f5p.JNB)) for c in (REF_CLASS, TEST_CLASS)}
    in_sig = (rec["bj"] >= s0) & (rec["bj"] < s1)
    for ci, cell in enumerate(cells):
        sel = rec["cell"] == cell
        bj = rec["bj"][sel]
        ref_sig = (rec["masks"][REF_CLASS] & in_sig)[sel]
        nq.append(n_q_for(int(ref_sig.sum())))
        st = (strata_of(rec["pt_hi"][sel], rec["pt_lo"][sel], ref_sig, nq[-1]) if int(ref_sig.sum()) >= 64
              else np.full(bj.shape, -1, dtype=np.int64))
        for c in (REF_CLASS, TEST_CLASS):
            m = rec["masks"][c][sel]
            H[c][ci] = fill(st, bj, m, f5p.JNB)
            R[c][ci] = np.bincount(bj[m], minlength=f5p.JNB)
    return H, R, cells, nq


def read_records(nparts=None):
    """The J/psi records of FND5p (same selection), with the two muon pts kept."""
    s = frozen()
    f5p, grid = s["F"], s["grid"]
    files = sorted(glob.glob(os.path.join(f5p.PAIRS, "part-*.npz")))
    files = files if nparts is None else files[:nparts]
    keep = {k: [] for k in ("event_id", "nMuon", "cell", "bj", "pt_hi", "pt_lo")}
    for p in files:
        with np.load(p) as d:
            pt1, pt2 = np.asarray(d["pt1"], dtype=np.float64), np.asarray(d["pt2"], dtype=np.float64)
            eta1, eta2 = np.asarray(d["eta1"], dtype=np.float64), np.asarray(d["eta2"], dtype=np.float64)
            m = np.asarray(d["m"], dtype=np.float64)
            nm, ev = np.asarray(d["nMuon"], dtype=np.int64), np.asarray(d["event_id"], dtype=np.int64)
        cell = np.asarray(grid.assign(pt1, eta1, pt2, eta2)["cell"], dtype=np.int64)
        bj = np.floor((m - f5p.JLO) / f5p.JW).astype(np.int64)
        sj = (cell >= 0) & (bj >= 0) & (bj < f5p.JNB) & np.isin(cell, f5p.ONIA)
        for k, v in (("event_id", ev), ("nMuon", nm), ("cell", cell), ("bj", bj),
                     ("pt_hi", np.maximum(pt1, pt2)), ("pt_lo", np.minimum(pt1, pt2))):
            keep[k].append(v[sj])
        print("read {} ({} records kept)".format(os.path.basename(p), int(sj.sum())))
    rec = {k: np.concatenate(v) for k, v in keep.items()}
    rec["inv"], rec["mult"], rec["n_events"] = f5p.event_index(rec["event_id"])
    rec["masks"] = f5p.class_masks(rec["nMuon"], rec["mult"])
    return rec


def analyse(rec):
    """Per cell and for the twelve cells together (strata = cell x pt bins)."""
    f5p = frozen()["F"]
    H, R, cells, nq = histograms(f5p, rec)
    rng = np.random.default_rng(SEED)
    out = {"class_counts": {k: int(v.sum()) for k, v in rec["masks"].items()}, "n_records": int(rec["cell"].size),
           "n_events": int(rec["n_events"]), "cells": {}}
    for ci, cell in enumerate(cells):
        out["cells"][str(cell)] = measure(f5p, R[REF_CLASS][ci], R[TEST_CLASS][ci], H[REF_CLASS][ci],
                                          H[TEST_CLASS][ci], rng)
        out["cells"][str(cell)]["n_q"] = nq[ci]
    n_s = N_Q_MAX * N_Q_MAX
    out["merged12"] = measure(f5p, R[REF_CLASS].sum(axis=0), R[TEST_CLASS].sum(axis=0),
                              H[REF_CLASS].reshape(len(cells) * n_s, -1),
                              H[TEST_CLASS].reshape(len(cells) * n_s, -1), rng)
    return out


def toy_records(rng, n, harder, stretch, shift):
    """Toy pairs inside one cell (mean pt of the two muons between 6 and 12 GeV): the mass resolution rises
    with the pts of the two muons; a flat background."""
    pt_hi = 4.0 + rng.exponential(6.0 if harder else 3.0, 4 * n)
    pt_lo = 3.5 + rng.exponential(2.0 if harder else 1.0, 4 * n)
    ok = (0.5 * (pt_hi + pt_lo) >= 6.0) & (0.5 * (pt_hi + pt_lo) < 12.0) & (pt_lo <= pt_hi)
    pt_hi, pt_lo = pt_hi[ok][:n], pt_lo[ok][:n]
    sig = rng.random(pt_hi.size) < 0.8
    width = stretch * (0.020 + 0.0015 * pt_hi + 0.0010 * pt_lo)
    m = np.where(sig, M_JPSI + shift + width * rng.standard_normal(pt_hi.size), rng.uniform(2.60, 3.55, pt_hi.size))
    return pt_hi, pt_lo, m


def toy_case(f5p, stretch, shift, n_q=N_Q_MAX):
    """Reference class and a harder test class through the same path as the data, as one cell."""
    rng = np.random.default_rng(31 + int(1000 * stretch) + int(1e6 * abs(shift)))
    a, b = toy_records(rng, 600000, False, 1.0, 0.0), toy_records(rng, 600000, True, stretch, shift)
    pt_hi, pt_lo, m = (np.concatenate(v) for v in zip(a, b))
    is_ref = np.arange(m.size) < a[0].size
    bj = np.floor((m - f5p.JLO) / f5p.JW).astype(np.int64)
    ok = (bj >= 0) & (bj < f5p.JNB)
    pt_hi, pt_lo, bj, is_ref = pt_hi[ok], pt_lo[ok], bj[ok], is_ref[ok]
    (_, _), (_, _), (s0, s1) = window(f5p)
    st = strata_of(pt_hi, pt_lo, is_ref & (bj >= s0) & (bj < s1), n_q)
    hr, hx = fill(st, bj, is_ref, f5p.JNB), fill(st, bj, ~is_ref, f5p.JNB)
    rr = np.bincount(bj[is_ref], minlength=f5p.JNB).astype(float)
    rx = np.bincount(bj[~is_ref], minlength=f5p.JNB).astype(float)
    return measure(f5p, rr, rx, hr, hx, np.random.default_rng(5)), hr


def known_answers():
    """(a) signal_rows equals the signal of FND5p's sbw.  (b) Same resolution law, harder test class: the raw
    width differs, the matched width does not.  (c) Test class 5 per cent wider at every pt: the matched
    difference is 5.  (d) Test class 1 MeV lower: the matched peak difference is -1 MeV."""
    f5p = frozen()["F"]
    out = {}
    same, h = toy_case(f5p, 1.0, 0.0)
    ref = np.array([f5p.sbw(row)[2] for row in h])
    d = float(np.max(np.abs(signal_rows(f5p, h) / ref - 1.0)))
    out["signal_rows"] = [d, 0.0, 1e-9, bool(d <= 1e-9)]
    out["raw_differs"] = [same["raw_rel_W"], 3.0, 0.0, bool(same["raw_rel_W"] > 3.0)]
    out["matched_same"] = [same["rel_W"], 0.0, 1.0, bool(abs(same["rel_W"]) <= 1.0)]
    wide, _ = toy_case(f5p, 1.05, 0.0)
    out["matched_wider"] = [wide["rel_W"], 5.0, 1.0, bool(abs(wide["rel_W"] - 5.0) <= 1.0)]
    low, _ = toy_case(f5p, 1.0, -1.0e-3)
    out["matched_shift"] = [low["d_med"] * 1e3, -1.0, 0.15, bool(abs(low["d_med"] * 1e3 + 1.0) <= 0.15)]
    out["verdicts"] = [float((same["verdict_W"], wide["verdict_W"], low["verdict_med"]) ==
                             ("same", "different", "different")), 1.0, 0.0,
                       bool((same["verdict_W"], wide["verdict_W"], low["verdict_med"]) ==
                            ("same", "different", "different"))]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    # for reading cells with few strata: what is left of a pure composition effect, by n_q (no criterion)
    out["left_by_n_q"] = {str(n): toy_case(f5p, 1.0, 0.0, n)[0]["rel_W"] for n in (2, 3, 4, 6, 8)}
    return out


def run_s1():
    t0 = time.time()
    f5p = frozen()["F"]
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy", "scipy"))}
    out["K1"] = T.check_inputs(P_INPUTS)
    out["K1"]["pairs_sha_in_fnd5p"] = bool(f5p.SHA["PAIRS"] == P_INPUTS[2][2])
    out["K1"]["pass"] = bool(out["K1"]["pass"] and out["K1"]["pairs_sha_in_fnd5p"])
    ka = known_answers()
    left = ka.pop("left_by_n_q")
    out["K2"] = {"items": T.plain(ka), "left_by_n_q": T.plain(left), "pass": bool(ka["all_pass"])}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def run_smoke():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    res = analyse(read_records(2))
    ok = bool(res["n_records"] > 0 and "rel_W" in res["merged12"])
    T.write_json(P_SMOKE, {"result": T.plain(res), "pass": ok, "script_sha256": TASK.script_sha256(),
                           "wall_s": time.time() - t0})
    if not ok:
        raise RuntimeError("smoke: no result for the twelve cells together")
    return {"json": P_SMOKE, "summary": "pass={} 记录 {}".format(ok, res["n_records"])}


def run_s2():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    if not T.load_json(P_SMOKE)["pass"]:
        raise RuntimeError("smoke did not pass")
    res = analyse(read_records(None))
    ref = T.load_json(P_REF)
    want = ref["ratio"]["merged12"][TEST_CLASS]
    rep = {"class_counts": bool(all(res["class_counts"][k] == int(ref["class_counts"][k]) for k in ref["class_counts"])),
           "raw_rel_W": [res["merged12"].get("raw_rel_W"), want["rel_W"]],
           "raw_d_med": [res["merged12"].get("raw_d_med"), want["d_med"]]}
    rep["pass"] = bool(rep["class_counts"] and abs(rep["raw_rel_W"][0] - rep["raw_rel_W"][1]) <= 1e-6
                       and abs(rep["raw_d_med"][0] - rep["raw_d_med"][1]) <= 1e-9)
    res.update({"reproduces_fnd5p": rep, "rule": {"conf": CONF, "size_W_percent": SIZE_W, "size_med_gev": SIZE_MED,
                                                    "n_q_max": N_Q_MAX, "s_per": S_PER, "q_cut": Q_CUT, "s_min": S_MIN, "n_rep": N_REP},
                "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0})
    T.write_json(P_OUT, T.plain(res))
    if not rep["pass"]:
        raise RuntimeError("the FND5p numbers are not reproduced: {}".format(rep))
    return {"json": P_OUT, "summary": "FND5p 的数复现={} 用时 {:.0f} s".format(rep["pass"], time.time() - t0)}


def row_text(name, r):
    if "rel_W" not in r:
        return "{}：没有可用的分层".format(name)
    return ("{}：分层 {}/{}，保留信号 {:.0f}% / {:.0f}% | 宽度差 未对齐 {:+.2f} ± {:.2f}%，对齐后 {:+.2f} ± {:.2f}% → {} | "
            "峰位差 未对齐 {:+.3f} ± {:.3f} MeV，对齐后 {:+.3f} ± {:.3f} MeV → {}").format(
                name, r["n_kept"], r["n_strata"], 100 * r["kept_frac_ref"], 100 * r["kept_frac_test"],
                r["raw_rel_W"], r["e_raw_rel_W"], r["rel_W"], r["e_rel_W"], r["verdict_W"],
                1e3 * r["raw_d_med"], 1e3 * r["e_raw_d_med"], 1e3 * r["d_med"], 1e3 * r["e_d_med"], r["verdict_med"])


def run_s3():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    res = T.load_json(P_OUT) if os.path.exists(P_OUT) else None
    lines = ["JPN1：S1 判据 {}".format(T.get(s1, "criteria"))]
    if res is not None:
        lines.append("记录 {}，事例 {}；各类记录数 {}；FND5p 的数复现 {}".format(
            res["n_records"], res["n_events"], res["class_counts"], T.get(res, "reproduces_fnd5p", "pass")))
        lines.append("规则：置信水平 {}；宽度差 {}% 以上算要紧；峰位差 {:.3f} MeV 以上算要紧".format(
            CONF, SIZE_W, 1e3 * SIZE_MED))
        lines.append("比较：{} 相对 {}（同一区域内按两个 μ 的 pT 分层对齐，每个区域 n_q × n_q 层，n_q 最多 {}）".format(
            TEST_CLASS, REF_CLASS, N_Q_MAX))
        lines.append(row_text("十二个区域合计", res["merged12"]))
        lines += [row_text("区域 {}（n_q = {}）".format(c, r.get("n_q")), r) for c, r in res["cells"].items()]
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_OUT if res is not None else P_S1, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "四项输入 sha256 相符；对齐方法的已知答案六项通过；all_pass 为真",
    "smoke": "读前两个数据分片，整条分析走通",
    "S2": "读全部 19 个分片；各类记录数、未对齐的宽度差与峰位差与 FND5p 的记录相同；S2_matched.json 写出",
    "S3": "JPN1_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "smoke": run_smoke, "S2": run_s2, "S3": run_s3}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
