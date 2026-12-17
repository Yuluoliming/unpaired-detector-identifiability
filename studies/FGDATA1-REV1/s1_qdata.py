# -*- coding: utf-8 -*-
"""FGDATA1-REV1, step S1 (CPU only): the data side of the Z charge rows of 8.8, built from the two open-data files.

Frozen text 8.1 / 8.8 -> code:
  8.1  records 12365, 12366 (Run2012B, C DoubleMuParked); exactly two muons in the event; each pT > 3.5 GeV, |eta| < 2.4
       (charges non-zero); Z: both muons store an impact parameter (|dxy| < 50 cm, 0 < error < 10 cm); read-in range
       77 <= m < 105 GeV; opposite sign (the charge rows use the opposite-sign pairs only: no background subtraction).
  8.8  q = 1/pT(+) - 1/pT(-); group = (coarse eta bin of mu+) * 8 + (coarse eta bin of mu-), bins of 0.6 from -2.4;
       four classes from a = sig((min pT - P)/tau_P) and b = sig((pT(mumu) - T)/tau_T):
       0 = a(1-b) "soft hi, pair lo", 1 = a b, 2 = (1-a)(1-b), 3 = (1-a) b;  row = 4 group + class (256 rows);
       soft mass window s = sig((m - 81)/0.25) sig((101 - m)/0.25).
       Data per row: S1 = sum s c, S2 = sum (s c)^2, Q2 = sum s c q^2 (no charge sign) and SQ = sum s c q (the row value
       R = SQ / S1); data error of the row var_d = (Q2 / S1) / (S1^2 / S2).
       Configurations: main (P 30, T 12), and the controls P25, T10, T14 (tau_P 0.5, tau_T 1.0 throughout).
The muon mass 0.1056583745 GeV; the mass is computed in float64 from the stored float32 kinematics.
Which rows enter (data S1 >= 400 AND the model's effective number >= 400) needs the model: s1_model_rows.py.

Known answers KA1, KA2: KNOWN_ANSWERS_AND_PREDICTIONS.md (written before this ran).
usage: CUDA_VISIBLE_DEVICES=-1 python -B s1_qdata.py [smoke]   -> S1_qdata_data.json, S1_qdata_data.npz
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import awkward as ak  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
from otus_analysis.paths import loc  # noqa: E402

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
FILES = [os.path.join(loc("d_opendata"), "12365", "Run2012B_DoubleMuParked.root"), os.path.join(loc("d_opendata"), "12366", "Run2012C_DoubleMuParked.root")]
ZW = os.path.join(loc("d_data"), "probe_cache", "z_wing_2026-12-09")
QF = os.path.join(ROOT, "probes", "2026-12-10_charge_rows_four_classes")
M_MU = 0.1056583745
CFG = {"main": (30.0, 0.5, 12.0, 1.0), "P25": (25.0, 0.5, 12.0, 1.0), "T10": (30.0, 0.5, 10.0, 1.0), "T14": (30.0, 0.5, 14.0, 1.0)}
LO, HI, TAU = 81.0, 101.0, 0.25
BR = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dxyErr"]


def sig(x):
    """The logistic function with full relative precision in both tails.
    Run 1 used 0.5 (1 + tanh(x / 2)), which cancels in the far negative tail (relative error ~1e-3 at x ~ -27): KA1 (b)
    failed in rows whose sums are ~1e-12 (NOTE.md).  The line was not changed."""
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def mass(pt1, e1, f1, pt2, e2, f2):
    E1 = np.sqrt(pt1 * pt1 * np.cosh(e1) ** 2 + M_MU * M_MU)
    E2 = np.sqrt(pt2 * pt2 * np.cosh(e2) ** 2 + M_MU * M_MU)
    return np.sqrt(np.clip(2 * M_MU * M_MU + 2 * (E1 * E2 - pt1 * pt2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))), 0, None))


def has_ip(dxy, err):
    return (np.abs(dxy) < 50.0) & (err > 0.0) & (err < 10.0)


def read_file(path, stop=None):
    """Opposite-sign pairs of the rule in 77 <= m < 105 GeV: per muon (+, -) pt, eta, phi (float64 of the stored float32) and m."""
    tree = uproot.open(path)["Events"]
    n = int(tree.num_entries)
    stop = n if stop is None else min(n, stop)
    ex = ThreadPoolExecutor(8)
    acc = {k: [] for k in ("ptp", "etap", "phip", "ptn", "etan", "phin", "m")}
    seen = {"events": 0, "two_muons": 0, "acceptance": 0, "os_rule_77_105": 0, "ss_rule_77_105": 0, "os_77_105_without_rule": 0}
    for b in tree.iterate(BR, step_size=1_000_000, entry_stop=stop, library="ak", decompression_executor=ex, interpretation_executor=ex):
        cnt = ak.to_numpy(b["nMuon"]).astype(np.int64)
        off = np.cumsum(cnt) - cnt
        two = cnt == 2
        i0 = off[two]
        v = {}
        for bn in BR[1:]:
            flat = ak.to_numpy(ak.flatten(b[bn]))
            assert flat.size == int(cnt.sum())
            v[bn] = (flat[i0], flat[i0 + 1])
        f = lambda bn, j: v[bn][j].astype(np.float64)
        pt1, pt2, e1, e2, f1, f2 = f("Muon_pt", 0), f("Muon_pt", 1), f("Muon_eta", 0), f("Muon_eta", 1), f("Muon_phi", 0), f("Muon_phi", 1)
        q1, q2 = v["Muon_charge"][0].astype(np.int64), v["Muon_charge"][1].astype(np.int64)
        acc_ok = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4) & (q1 * q2 != 0)
        rule = has_ip(f("Muon_dxy", 0), f("Muon_dxyErr", 0)) & has_ip(f("Muon_dxy", 1), f("Muon_dxyErr", 1))
        m = mass(pt1, e1, f1, pt2, e2, f2)
        rng = acc_ok & (m >= 77.0) & (m < 105.0)
        os_ = rng & (q1 * q2 < 0)
        sel = os_ & rule
        seen["events"] += int(cnt.size)
        seen["two_muons"] += int(two.sum())
        seen["acceptance"] += int(acc_ok.sum())
        seen["os_rule_77_105"] += int(sel.sum())
        seen["ss_rule_77_105"] += int((rng & (q1 * q2 > 0) & rule).sum())
        seen["os_77_105_without_rule"] += int(os_.sum())
        first_pos = q1[sel] > 0
        P1, P2 = (pt1[sel], e1[sel], f1[sel]), (pt2[sel], e2[sel], f2[sel])
        for k, a, c in zip(("pt", "eta", "phi"), P1, P2):
            acc[k + "p"].append(np.where(first_pos, a, c))
            acc[k + "n"].append(np.where(first_pos, c, a))
        acc["m"].append(m[sel])
    out = {k: np.concatenate(a) for k, a in acc.items()}
    seen["entries_read"] = stop
    return out, seen


def ebin(eta):
    return np.clip(np.floor((eta + 2.4) / 0.6).astype(np.int64), 0, 7)


def sums(p, cfg, swap=False):
    """Per row (256): S1, S2, Q2, SQ.  swap: the two muons' charge labels exchanged (KA2)."""
    P, tP, T, tT = CFG[cfg]
    ptp, etap, phip, ptn, etan, phin = (p[k] for k in ("ptp", "etap", "phip", "ptn", "etan", "phin"))
    if swap:
        ptp, etap, phip, ptn, etan, phin = ptn, etan, phin, ptp, etap, phip
    s = sig((p["m"] - LO) / TAU) * sig((HI - p["m"]) / TAU)
    q = 1.0 / ptp - 1.0 / ptn
    a = sig((np.minimum(ptp, ptn) - P) / tP)
    pll = np.sqrt(np.clip(ptp * ptp + ptn * ptn + 2.0 * ptp * ptn * np.cos(phip - phin), 1e-12, None))
    b = sig((pll - T) / tT)
    g = ebin(etap) * 8 + ebin(etan)
    out = np.zeros((4, 256))
    for c, wc in enumerate((a * (1.0 - b), a * b, (1.0 - a) * (1.0 - b), (1.0 - a) * b)):
        sc = s * wc
        row = 4 * g + c
        for k, v in enumerate((sc, sc * sc, sc * q * q, sc * q)):
            out[k] += np.bincount(row, weights=v, minlength=256)
    return out


def transpose_rows(A):
    """Row index 4 (8 i + j) + c -> 4 (8 j + i) + c."""
    B = A.reshape(A.shape[:-1] + (8, 8, 4))
    return np.swapaxes(B, -3, -2).reshape(A.shape)


def main():
    t0 = time.time()
    parts, seen = [], {}
    for path in FILES:
        p, s = read_file(path, stop=300_000 if SMOKE else None)
        parts.append(p)
        seen[os.path.basename(path)] = s
        print("%s: %s (%.0f s)" % (os.path.basename(path), json.dumps(s), time.time() - t0), flush=True)
    pairs = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = int(pairs["m"].size)
    S = {c: sums(pairs, c) for c in CFG}
    out = {"label": "FGDATA1-REV1 S1: data side of the Z charge rows (8.8), clean-room; the rows that enter need the model (s1_model_rows.py)",
           "smoke": SMOKE, "files": FILES, "per_file": seen, "pairs": n, "configurations": {}, "known_answers": {}}
    for c in CFG:
        S1, S2_, Q2, SQ = S[c]
        with np.errstate(divide="ignore", invalid="ignore"):
            R = SQ / S1
            var_d = (Q2 / S1) / (S1 ** 2 / S2_)
        P, tP, T, tT = CFG[c]
        out["configurations"][c] = {"P": P, "tau_P": tP, "T": T, "tau_T": tT, "sum_S1": float(S1.sum()),
                                    "rows_with_data_S1_at_least_400_per_class": [int(((S1 >= 400) & (np.arange(256) % 4 == k)).sum()) for k in range(4)],
                                    "S1": S1.tolist(), "S2": S2_.tolist(), "Q2": Q2.tolist(), "SQ": SQ.tolist(),
                                    "R_data": [float(v) if np.isfinite(v) else None for v in R], "var_data": [float(v) if np.isfinite(v) else None for v in var_d]}
    K = out["known_answers"]
    if not SMOKE:
        # KA1 (a) count, (b) against the stored blind sums, (c) the main sum, (d) data-only row counts
        ref = np.load(os.path.join(QF, "qf_data_z.npz"))
        rj = json.load(open(os.path.join(QF, "qf_data_z.json"), encoding="utf-8"))
        names = [str(s) for s in ref["names"]]
        worst = 0.0
        for c in CFG:
            i = names.index(c)
            for k, key in ((0, "S1"), (1, "S2"), (2, "Q2")):
                a, b = S[c][k], ref[key][i].reshape(-1)
                ok = b > 0
                worst = max(worst, float(np.max(np.abs(a[ok] - b[ok]) / b[ok])))
        cnt_ok = all(out["configurations"][c]["rows_with_data_S1_at_least_400_per_class"] == rj["rows_with_S1_at_least_400"][c] for c in CFG)
        K["KA1"] = {"a_pairs": n, "a_line": 4889949, "a_pass": n == 4889949,
                    "b_largest_relative_difference_S1_S2_Q2": worst, "b_line": 1e-9, "b_pass": bool(worst <= 1e-9),
                    "c_sum_S1_main": out["configurations"]["main"]["sum_S1"], "c_line": 4640315.0945520,
                    "c_pass": bool(abs(out["configurations"]["main"]["sum_S1"] - 4640315.0945520) <= 1e-4),
                    "d_counts": {c: out["configurations"][c]["rows_with_data_S1_at_least_400_per_class"] for c in CFG},
                    "d_reference": {c: rj["rows_with_S1_at_least_400"][c] for c in CFG}, "d_pass": bool(cnt_ok)}
        K["KA1"]["pass"] = bool(K["KA1"]["a_pass"] and K["KA1"]["b_pass"] and K["KA1"]["c_pass"] and K["KA1"]["d_pass"])
        # cross-check (not a written known answer): the same sums from the z_wing cache files
        cz = []
        for nm in ("dmB", "dmC"):
            z = np.load(os.path.join(ZW, "pairs_%s.npz" % nm))
            keep = z["os"] & (z["m"] >= 77.0) & (z["m"] < 105.0) & has_ip(z["dxy1"].astype(np.float64), z["dxyErr1"].astype(np.float64)) & \
                has_ip(z["dxy2"].astype(np.float64), z["dxyErr2"].astype(np.float64))
            fp = z["q1"][keep] > 0
            d = {"m": z["m"][keep]}
            for k in ("pt", "eta", "phi"):
                a1, a2 = z[k + "1"][keep].astype(np.float64), z[k + "2"][keep].astype(np.float64)
                d[k + "p"], d[k + "n"] = np.where(fp, a1, a2), np.where(fp, a2, a1)
            cz.append(d)
        cz = {k: np.concatenate([d[k] for d in cz]) for k in cz[0]}
        Sc = sums(cz, "main")
        K["cross_check_z_wing_cache"] = {"pairs": int(cz["m"].size),
                                         "largest_relative_difference_main_S1_S2_Q2_SQ": [float(np.max(np.abs(S["main"][k] - Sc[k]) / np.maximum(np.abs(Sc[k]), 1e-300)) if np.any(Sc[k] != 0) else 0.0) for k in range(4)]}
    # KA2: charge exchange
    worst_s, worst_q = 0.0, 0.0
    for c in CFG:
        W = sums(pairs, c, swap=True)
        T_ = transpose_rows(W)
        for k in range(3):
            ok = S[c][k] > 0
            worst_s = max(worst_s, float(np.max(np.abs(T_[k][ok] - S[c][k][ok]) / S[c][k][ok])))
        worst_q = max(worst_q, float(np.max(np.abs(T_[3] + S[c][3])) / np.max(np.abs(S[c][3]))))
    K["KA2"] = {"largest_relative_difference_S1_S2_Q2": worst_s, "SQ_antisymmetry_max_abs_over_max": worst_q, "line": 1e-12,
                "pass": bool(worst_s <= 1e-12 and worst_q <= 1e-12)}
    out["wall_s"] = time.time() - t0
    tag = "_smoke" if SMOKE else ""
    json.dump(out, open(os.path.join(HERE, "S1_qdata_data%s.json" % tag), "w", encoding="utf-8"), indent=1)
    np.savez(os.path.join(HERE, "S1_qdata_data%s.npz" % tag), names=np.array(list(CFG)), **{k: np.stack([S[c][i] for c in CFG]) for i, k in enumerate(("S1", "S2", "Q2", "SQ"))})
    print("pairs %d ; known answers %s ; %.0f s" % (n, json.dumps(K, default=float)[:1500], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
