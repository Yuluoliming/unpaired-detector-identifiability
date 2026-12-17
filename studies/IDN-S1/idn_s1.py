# -*- coding: utf-8 -*-
"""IDN-S1 driver -- sixteen sample-only readings that are sensitive to the single-muon response: do they see
(1) wrong responses injected on the true response, (2) the 130 networks saved by IDN-B5?

Run only as: "<PY>" -B "<OUT>\\idn_s1.py" --step <S1 | inject | M_01 ... M_05 | S4>
Reads the frozen IDN-B5 driver and its records and models (studies\\IDN-B5), idn_lib.py and what they read.
Writes S1_checks.json, S2_injections.json, S3_models.json, S4_summary.json and the closing block next to itself.

The readings need no pairs: each compares generated events with the events of the data side.  Cells are taken
from the reconstructed eta.  Four families:
  A   pm_*    width of the pseudo-mass of one muon (its momentum, the direction of the other muon), per cell
              of that muon (charge x barrel / endcap);
  A'  pmc_*   the same on coplanar pairs only (acoplanarity below the median of the data side);
  B   w1pt_*  distance between the pT spectra of the muons of a cell, generated against data;
  C   mw_*    width of the mass, per region class of the pair (bb, positive barrel + negative endcap,
              positive endcap + negative barrel, ee).
"""
import functools
import math
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

P_B5 = os.path.join(ROOT, "studies", "IDN-B5")
P_INPUTS = (
    ("LIB", os.path.join(ROOT, "task_book", "idn", "idn_lib.py"),
     "9d35d79eea5aba3c1c1b17df62f8a9a5664ced3ef216d9578b43f50e48452bad"),
    ("B5", os.path.join(P_B5, "idn_b5.py"), "5824d68a4b76898199f0acb756c9ff586ca320f6a37a597650489da017c891fb"),
    ("TRN", os.path.join(P_B5, "idn_train_v14.py"), "af7cc58054d74bf6e9841073f4f8fed64c99a989326373d1011c309ec2af8828"),
    ("PAIRED", os.path.join(P_B5, "S2_paired_runs.json"),
     "509602628d13ed0007e270f9540968b6e22c400a45abe5797dea20938644c80b"),
    ("UNPAIRED", os.path.join(P_B5, "S4_unpaired_runs.json"),
     "3d5962b7cf4a814bed141dc2a0634bbd2d41e1b6390a62b5a7ad0a4dd5a8dcc3"),
)

TASK = T.Task("IDN-S1", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_INJ = TASK.path("S2_injections.json")
P_MOD = TASK.path("S3_models.json")
P_SUM = TASK.path("S4_summary.json")

CONF = 0.997
N_BLOCK = 20
PER_STEP = 26                # models per command
N_Q = 200                    # quantiles of the distance between two pT spectra
CELLS = ("pos_bar", "neg_bar", "pos_end", "neg_end")
CLASSES = ("bb", "pb_ne", "pe_nb", "ee")
FAMILIES = {"A": tuple("pm_" + c for c in CELLS), "A2": tuple("pmc_" + c for c in CELLS),
            "B": tuple("w1pt_" + c for c in CELLS), "C": tuple("mw_" + c for c in CLASSES)}
WIDTHS = FAMILIES["A"] + FAMILIES["A2"] + FAMILIES["C"]          # summary statistics: z
READINGS = FAMILIES["A"] + FAMILIES["A2"] + FAMILIES["B"] + FAMILIES["C"]
# name -> (width factor per true cell in the order of CELLS, shift per cell in units of the cell width, rho)
INJECTIONS = {
    "I0_true": ((1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), 0.0),
    "I1_narrow_corr": ((0.8, 0.8, 0.8, 0.8), (0.0, 0.0, 0.0, 0.0), 1.0 / 0.8 ** 2 - 1.0),
    "I1b_narrow_corr09": ((0.8, 0.8, 0.8, 0.8), (0.0, 0.0, 0.0, 0.0), 0.9),
    "I2_charge": ((0.6, math.sqrt(2.0 - 0.6 ** 2), 0.6, math.sqrt(2.0 - 0.6 ** 2)), (0.0, 0.0, 0.0, 0.0), 0.0),
    "I3_region": ((1.24, 1.24, 0.855, 0.855), (0.0, 0.0, 0.0, 0.0), 0.0),
    "I4_median": ((1.0, 1.0, 1.0, 1.0), (0.175, -0.175, 0.175, -0.175), 0.0),
}
GROSS = ((5.0, 5.0, 5.0, 5.0), (0.0, 0.0, 0.0, 0.0), 0.0)        # known answer only: every width times five
STACK = {}


def line(n_items=len(READINGS)):
    """The largest |z| of n_items readings of a correct model stays below this with probability CONF at least."""
    return float(stats.t.ppf(1.0 - (1.0 - CONF) / n_items / 2.0, N_BLOCK - 1))


def seen_verdict(k, n):
    """k of n samples are above the line.  The binomial rule of IDN-B5 (share 0.5, level CONF)."""
    if n < 1:
        return "no_runs"
    if stats.binom.sf(k - 1, n, 0.5) < 1.0 - CONF:
        return "seen"
    if stats.binom.cdf(k, n, 0.5) < 1.0 - CONF:
        return "not_seen"
    return "undetermined"


def stack():
    """idn_lib, the frozen IDN-B5 driver (with its own stack), the full world, the block index sets."""
    if not STACK:
        sha = {row[0]: row[2] for row in P_INPUTS}
        b5 = T.load_frozen("idn_b5", P_INPUTS[1][1], sha["B5"])
        s = b5.stack()
        wd = b5.world(1, False)
        STACK.update({"B5": b5, "L": s["L"], "TR": s["TR"], "wd": wd, "E": wd["E"]})
    return STACK


# ----------------------------------------------------------------------------- the readings
def pseudo_mass(lib, pt, eta, phi):
    """(n, 2): column k is the pseudo-mass built from the momentum of muon k and the direction of the other,
    M_k^2 = 2 p_k pT_k (p_other / pT_other) (1 - cos theta)."""
    v = lib.p4(pt, eta, phi)
    p = np.sqrt((v[:, :, :3] ** 2).sum(axis=2))
    cos_t = (v[:, 0, :3] * v[:, 1, :3]).sum(axis=1) / (p[:, 0] * p[:, 1])
    ch = np.cosh(eta)
    return np.sqrt(np.maximum(2.0 * p * pt * ch[:, ::-1] * (1.0 - cos_t)[:, None], 1.0e-300))


def sample_stats(lib, pt, eta, phi, acop_cut):
    """The twelve widths of one sample of events, and the sorted pT of the muons of each cell."""
    o = lib.pair_obs(pt, eta, phi)
    bar = np.abs(eta) < lib.ETA_SPLIT
    lnp = np.log(pseudo_mass(lib, pt, eta, phi) / lib.M_Z)
    lnm = np.log(np.maximum(o["m"], 1.0e-300) / lib.M_Z)
    copl = o["acop"] < acop_cut
    cell = {"pos_bar": (0, bar[:, 0]), "neg_bar": (1, bar[:, 1]), "pos_end": (0, ~bar[:, 0]), "neg_end": (1, ~bar[:, 1])}
    cls = {"bb": bar[:, 0] & bar[:, 1], "pb_ne": bar[:, 0] & ~bar[:, 1], "pe_nb": ~bar[:, 0] & bar[:, 1],
           "ee": ~bar[:, 0] & ~bar[:, 1]}
    out, spectra = {}, {}
    for c, (col, m) in cell.items():
        out["pm_" + c] = lib.sig68(lnp[m, col])
        out["pmc_" + c] = lib.sig68(lnp[m & copl, col])
        spectra[c] = np.sort(pt[m, col])
    for c, m in cls.items():
        out["mw_" + c] = lib.sig68(lnm[m])
    return out, spectra


def w1(a, b):
    """Distance between two sorted samples: mean absolute difference of N_Q quantiles."""
    q = (np.arange(N_Q) + 0.5) / N_Q
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def reference(lib, E):
    """Per block: the index sets, and the statistics of the true response on the prior side and on the data
    side.  Also the coplanarity cut (median of the acoplanarity of the data side)."""
    d = E["part"] == lib.PART_D
    cut = float(np.median(lib.pair_obs(E["xpt"][d], E["xeta"][d], E["xphi"][d])["acop"]))
    blocks = []
    for ip, idd in lib.block_sets(E):
        s_p, sp_p = sample_stats(lib, E["xpt"][ip], E["xeta"][ip], E["xphi"][ip], cut)
        s_d, sp_d = sample_stats(lib, E["xpt"][idd], E["xeta"][idd], E["xphi"][idd], cut)
        blocks.append({"ip": ip, "s_p": s_p, "s_d": s_d, "sp_d": sp_d,
                       "w1_true": {c: w1(sp_p[c], sp_d[c]) for c in CELLS}})
    null_se = {k: float(np.std([b["s_p"][k] - b["s_d"][k] for b in blocks], ddof=1) / math.sqrt(len(blocks)))
               for k in WIDTHS}
    return {"acop_cut": cut, "blocks": blocks, "null_se": null_se}


def read(lib, ref, cand):
    """The sixteen readings of a candidate: {"value": z or t per reading, "rel": relative change of a width
    (or the mean extra distance in GeV), "max_abs", "max_name", "above": readings above the line}."""
    dz = {k: [] for k in WIDTHS}
    dw = {c: [] for c in CELLS}
    tr = {k: [] for k in WIDTHS}
    for b in ref["blocks"]:
        ip = b["ip"]
        s, sp = sample_stats(lib, cand["pt"][ip], cand["eta"][ip], cand["phi"][ip], ref["acop_cut"])
        for k in WIDTHS:
            dz[k].append(s[k] - b["s_p"][k])
            tr[k].append(b["s_p"][k])
        for c in CELLS:
            dw[c].append(w1(sp[c], b["sp_d"][c]) - b["w1_true"][c])
    value, rel = {}, {}
    for k in WIDTHS:
        value[k] = float(np.mean(dz[k]) / ref["null_se"][k])
        rel[k] = float(np.mean(dz[k]) / np.mean(tr[k]))
    for c in CELLS:
        d = np.asarray(dw[c], dtype=np.float64)
        se = float(d.std(ddof=1) / math.sqrt(d.size))
        value["w1pt_" + c] = float(d.mean() / se) if se > 0.0 else 0.0
        rel["w1pt_" + c] = float(d.mean())
    name = max(READINGS, key=lambda k: abs(value[k]))
    return {"value": value, "rel": rel, "max_abs": abs(value[name]), "max_name": name,
            "above": [k for k in READINGS if abs(value[k]) > line()]}


def family_of(name):
    return [f for f, keys in FAMILIES.items() if name in keys][0]


# ----------------------------------------------------------------------------- injections
def true_cells(lib, E):
    bar = np.abs(E["teta"]) < lib.ETA_SPLIT
    return {"pos_bar": (0, bar[:, 0]), "neg_bar": (1, bar[:, 1]), "pos_end": (0, ~bar[:, 0]), "neg_end": (1, ~bar[:, 1])}


def inject(lib, E, spec):
    """A wrong response made from the true one.  In each true cell the residual r = pT_true / pT_reco - 1 is
    standardised (median 0, 68% half-width 1); with rho != 0 the two muons of a pair are mixed so that their
    standardised residuals have the correlation rho; then the residual of the cell is given the width
    factor and the shift of spec.  Directions are those of the true response."""
    width, shift, rho = spec
    if rho == 0.0 and all(w == 1.0 for w in width) and all(x == 0.0 for x in shift):
        return lib.cand_true(E)          # the true response itself, bit for bit
    cells = true_cells(lib, E)
    r = E["r"]
    u = np.zeros_like(r)
    med, sig = {}, {}
    for c, (col, m) in cells.items():
        med[c], sig[c] = float(np.median(r[m, col])), lib.sig68(r[m, col])
        u[m, col] = (r[m, col] - med[c]) / sig[c]
    if rho != 0.0:
        a = 0.5 * math.asin(rho)
        u = np.stack([math.cos(a) * u[:, 0] + math.sin(a) * u[:, 1],
                      math.sin(a) * u[:, 0] + math.cos(a) * u[:, 1]], axis=1)
    r2 = np.zeros_like(r)
    for i, c in enumerate(CELLS):
        col, m = cells[c]
        x = u[m, col]
        x = (x - np.median(x)) / lib.sig68(x)
        r2[m, col] = med[c] + sig[c] * (width[i] * x + shift[i])
    bad = ~(1.0 + r2 > 0.05)
    pt = np.where(bad, E["xpt"], E["tpt"] / np.where(bad, 1.0, 1.0 + r2))
    return {"pt": pt, "eta": E["xeta"], "phi": E["xphi"], "n_invalid": int(np.count_nonzero(bad))}


def truth_of(lib, E, cand):
    """What the candidate really is, from the truth (all events): cell widths, cell shifts, correlation, mass."""
    ro = lib.readout(E, cand, np.ones(E["n"], dtype=bool))
    return {"width": [ro["width_ratio_" + c] for c in CELLS], "shift": [ro["med_shift_" + c] for c in CELLS],
            "corr_pm": ro["corr_pm"], "mass_width_ratio": ro["mass_width_ratio"], "width_ratio": ro["width_ratio"]}


# ----------------------------------------------------------------------------- steps
def toy_checks(lib):
    """Known answers that need no world.  (a) pseudo-mass: for a pair with equal pT (a Z at rest in the
    transverse plane) both pseudo-masses equal the mass.  (b) w1 of a sample and the same sample shifted by
    0.3 is 0.3.  (c) the line and the binomial rule at their edges."""
    rng = np.random.default_rng(20261122)
    out = {}
    n = 2000
    pt = np.repeat(rng.uniform(25.0, 60.0, n)[:, None], 2, axis=1)
    eta = rng.uniform(-2.4, 2.4, (n, 2))
    ph = rng.uniform(-math.pi, math.pi, n)
    phi = np.stack([ph, ph + math.pi], axis=1)
    dev = float(np.max(np.abs(pseudo_mass(lib, pt, eta, phi) / lib.pair_obs(pt, eta, phi)["m"][:, None] - 1.0)))
    out["pseudo_mass_equal_pt"] = [dev, 0.0, 1e-4, bool(dev <= 1e-4)]
    a = np.sort(rng.normal(40.0, 8.0, 5000))
    d = w1(a + 0.3, a)
    out["w1_shift"] = [d, 0.3, 1e-9, bool(abs(d - 0.3) <= 1e-9)]
    out["line_16"] = [line(16), 4.618, 2e-3, bool(abs(line(16) - 4.618) <= 2e-3)]
    out["line_20"] = [line(20), 4.717, 2e-3, bool(abs(line(20) - 4.717) <= 2e-3)]
    edges = {(10, 10): "seen", (9, 10): "undetermined", (1, 10): "undetermined", (0, 10): "not_seen",
             (23, 30): "seen", (22, 30): "undetermined", (8, 30): "undetermined", (7, 30): "not_seen", (0, 0): "no_runs"}
    for (k, m), want in edges.items():
        got = seen_verdict(k, m)
        out["seen_{}_of_{}".format(k, m)] = [float(got == want), 1.0, 0.0, bool(got == want)]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


def run_s1():
    t0 = time.time()
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy", "scipy", "torch"))}
    out["K1"] = T.check_inputs(P_INPUTS)
    s = stack()
    lib, b5, E = s["L"], s["B5"], s["E"]
    out["device"] = b5.DEV
    k1b = T.check_inputs(b5.P_INPUTS)
    out["K1"]["inputs_of_b5"] = bool(k1b["pass"])
    out["K1"]["pass"] = bool(out["K1"]["pass"] and k1b["pass"])
    out["K2"] = {"items": T.plain(toy_checks(lib))}
    out["K2"]["pass"] = bool(out["K2"]["items"]["all_pass"])
    ref = reference(lib, E)
    # K3: the true response read against itself gives zero everywhere; every width times five is above the line
    # in families A and C, with a positive sign.
    zero = read(lib, ref, lib.cand_true(E))
    gross_c = inject(lib, E, GROSS)
    gross, gross_t = read(lib, ref, gross_c), truth_of(lib, E, gross_c)
    k3 = {"zero_max_abs": zero["max_abs"], "gross_values": gross["value"], "gross_truth_width": gross_t["width"],
          "acop_cut": ref["acop_cut"], "null_se": ref["null_se"]}
    k3["pass"] = bool(zero["max_abs"] == 0.0 and all(gross["value"][k] > line() for k in FAMILIES["A"] + FAMILIES["C"])
                      and max(abs(w - 5.0) for w in gross_t["width"]) <= 1e-9)
    out["K3"] = k3
    # K4: every injection is what its specification says (widths, shifts exactly; the correlation roughly).
    k4 = {}
    for name, spec in INJECTIONS.items():
        tr = truth_of(lib, E, inject(lib, E, spec))
        k4[name] = {"width": tr["width"], "shift": tr["shift"], "corr_pm": tr["corr_pm"],
                    "ok": bool(max(abs(a - b) for a, b in zip(tr["width"], spec[0])) <= 1e-9
                               and max(abs(a - b) for a, b in zip(tr["shift"], spec[1])) <= 1e-9
                               and abs(tr["corr_pm"] - spec[2] - (0.0 if spec[2] else zero_corr(lib, E))) <= 0.05)}
    out["K4"] = {"items": k4, "pass": bool(all(v["ok"] for v in k4.values()))}
    recs = b5_records()
    out["K5"] = {"n_models": len(recs), "n_files": len([r for r in recs if os.path.exists(model_file(r))])}
    out["K5"]["pass"] = bool(out["K5"]["n_models"] == 130 and out["K5"]["n_files"] == 130)
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={} 线={:.3f}".format(out["all_pass"], out["criteria"], line())}


def zero_corr(lib, E):
    """The correlation of the two muons in the true response (the reference of an injection with rho = 0)."""
    return truth_of(lib, E, lib.cand_true(E))["corr_pm"]


def run_inject():
    """Step 1: the injections, read by the sixteen new readings and by the twenty checks of IDN-B5."""
    t0 = time.time()
    TASK.freeze_check(P_S1)
    s = stack()
    lib, b5, E = s["L"], s["B5"], s["E"]
    ref = reference(lib, E)
    cands = {name: inject(lib, E, spec) for name, spec in INJECTIONS.items()}
    old = lib.evaluate_candidates(E, cands)["cands"]
    rows = {}
    for name, cand in cands.items():
        rec = {"loss_t": {k: v["t"] for k, v in old[name]["loss"].items()},
               "probe_z": {k: old[name]["probe"][k]["z"] for k in b5.PROBES}}
        new = read(lib, ref, cand)
        rows[name] = {"spec": {"width": list(INJECTIONS[name][0]), "shift": list(INJECTIONS[name][1]),
                               "rho": INJECTIONS[name][2]},
                      "truth": truth_of(lib, E, cand), "n_invalid": cand["n_invalid"],
                      "old_z_max": b5.sample_z_max(rec) if name != "I0_true" else 0.0,
                      "old_line": b5.sample_line(len(b5.sample_values(rec))),
                      "old_pass": bool(name == "I0_true" or b5.pass_sample(rec)),
                      "old_values": rec, "new": new, "seen_new": bool(new["max_abs"] > line()),
                      "families_above": sorted(set(family_of(k) for k in new["above"]))}
        print("{} old max {:.2f} new max {:.2f} ({})".format(name, rows[name]["old_z_max"], new["max_abs"], new["max_name"]))
    n_seen = int(sum(r["seen_new"] for k, r in rows.items() if k != "I0_true"))
    T.write_json(P_INJ, {"rows": T.plain(rows), "line_new": line(), "n_seen": n_seen, "gate_open": bool(n_seen > 0),
                         "acop_cut": ref["acop_cut"], "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0})
    return {"json": P_INJ, "summary": "注入 {} 种里被新读数看到 {} 种；线 {:.3f}".format(len(rows) - 1, n_seen, line())}


def b5_records():
    return T.load_json(P_INPUTS[3][1])["runs"] + T.load_json(P_INPUTS[4][1])["runs"]


def model_file(rec):
    return os.path.join(P_B5, "models", rec["model"]["file"])


def chunks():
    return [(lo, min(lo + PER_STEP, 130)) for lo in range(0, 130, PER_STEP)]


def run_models(k):
    """Step 2, chunk k: each saved network generates the sample IDN-B5 scored (same seed); the four cell widths
    must be the recorded ones; then the sixteen readings."""
    t0 = time.time()
    TASK.freeze_check(P_S1)
    if not T.load_json(P_INJ)["gate_open"]:
        raise RuntimeError("no injection was seen by the new readings: step 2 is not run")
    s = stack()
    lib, b5, trn, wd, E = s["L"], s["B5"], s["TR"], s["wd"], s["E"]
    recs = b5_records()
    lo, hi = chunks()[k]
    rows = T.load_json(P_MOD)["rows"] if os.path.exists(P_MOD) else []
    if len(rows) != lo:
        raise RuntimeError("step M_{:02d} starts at model {} but {} are recorded".format(k + 1, lo + 1, len(rows)))
    ref = reference(lib, E)
    test_sel = E["part"] == lib.PART_T
    for i in range(lo, hi):
        r = recs[i]
        path = model_file(r)
        if T.sha256_file(path) != r["model"]["sha256"]:
            raise RuntimeError("model file is not the recorded one: " + path)
        cand = trn.generate(b5.load_model(r["arch"], r["seed"], path), wd["data"], E, r["seed"] + 1000, 0)
        ro = lib.readout(E, cand, test_sel)
        diff = max(abs(float(ro["width_ratio_" + c]) - float(r["test"]["width_ratio_" + c])) for c in CELLS)
        if not diff <= 1e-9:
            raise RuntimeError("model {} does not give back its recorded widths (difference {})".format(path, diff))
        new = read(lib, ref, cand)
        rows.append(T.plain({"arch": r["arch"], "training": r["training"], "seed": r["seed"],
                             "cells_true": [r["test"]["width_ratio_" + c] for c in CELLS], "regen_diff": diff,
                             "old_pass": b5.pass_sample(r), "new": new, "seen_new": bool(new["max_abs"] > line())}))
        T.write_json(P_MOD, {"rows": rows, "n_planned": 130, "line_new": line(), "script_sha256": TASK.script_sha256()})
    return {"json": P_MOD, "summary": "第 {} 到 {} 个模型完成，累计 {} 个，本步 {:.0f} s".format(
        lo + 1, hi, len(rows), time.time() - t0)}


def summary_rows(rows):
    out = []
    order = []
    for r in rows:
        if (r["arch"], r["training"]) not in order:
            order.append((r["arch"], r["training"]))
    for arch, training in order:
        g = [r for r in rows if r["arch"] == arch and r["training"] == training]
        k = int(sum(r["seen_new"] for r in g))
        fam = {f: int(sum(any(x in keys for x in r["new"]["above"]) for r in g)) for f, keys in FAMILIES.items()}
        top = {}
        for r in g:
            top[r["new"]["max_name"]] = top.get(r["new"]["max_name"], 0) + 1
        out.append({"arch": arch, "training": training, "n": len(g), "k_seen": k, "verdict": seen_verdict(k, len(g)),
                    "seen_by_family": fam, "top_reading": top, "old_pass": int(sum(r["old_pass"] for r in g)),
                    "max_abs_median": float(np.median([r["new"]["max_abs"] for r in g])),
                    "max_abs_min": float(min(r["new"]["max_abs"] for r in g)),
                    "median_abs_value": {x: float(np.median([abs(r["new"]["value"][x]) for r in g])) for x in READINGS},
                    "median_rel": {x: float(np.median([r["new"]["rel"][x] for r in g])) for x in READINGS}})
    return out


def run_s4():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    inj = T.load_json(P_INJ) if os.path.exists(P_INJ) else None
    rows = T.load_json(P_MOD)["rows"] if os.path.exists(P_MOD) else []
    summ = summary_rows(rows) if rows else []
    T.write_json(P_SUM, {"rows": summ, "line_new": line(), "n_models": len(rows), "script_sha256": TASK.script_sha256()})
    lines = ["IDN-S1：注入 {}；模型 {}/130".format("已做" if inj else "未做", len(rows)),
             "S1 判据 {}".format(T.get(s1, "criteria")),
             "规则：16 个新读数里最大的 |z| 超过 {:.3f} 算被看到；一种网络过半的训练被看到算看得到（99.7%）".format(line())]
    if inj:
        lines.append("第 1 步，每行：注入 | 真值读数：四格宽度比，相关，质量宽度比 | 原有 20 项：最大 |z|，通过否 | "
                     "新读数：最大 |z|，是哪个，超线的族")
        for name, r in inj["rows"].items():
            lines.append("{} | {}，{:+.3f}，{:.3f} | {:.2f}，{} | {:.2f}，{}，{}".format(
                name, " ".join("{:.3f}".format(w) for w in r["truth"]["width"]), r["truth"]["corr_pm"],
                r["truth"]["mass_width_ratio"], r["old_z_max"], "通过" if r["old_pass"] else "不通过",
                r["new"]["max_abs"], r["new"]["max_name"], "".join(r["families_above"]) or "无"))
    if summ:
        lines.append("第 2 步，每行：网络 训练方式 | 被新读数看到的次数与判定 | 各族看到的次数 A A2 B C | "
                     "原有 20 项通过的次数 | 最大 |z| 的中位数与最小值 | 最常居首的读数")
        for r in summ:
            top = max(r["top_reading"], key=r["top_reading"].get)
            lines.append("{} {} | {}/{} {} | {} {} {} {} | {} | {:.1f}，{:.1f} | {}（{} 次）".format(
                r["arch"], r["training"], r["k_seen"], r["n"], r["verdict"], r["seen_by_family"]["A"],
                r["seen_by_family"]["A2"], r["seen_by_family"]["B"], r["seen_by_family"]["C"], r["old_pass"],
                r["max_abs_median"], r["max_abs_min"], top, r["top_reading"][top]))
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_SUM, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "五项输入与 IDN-B5 的九项输入 sha256 相符；伪质量、谱的距离、线、二项规则的已知答案通过；真响应对自己的读数全是零，宽度乘 5 在 A 族与 C 族全部超线；每个注入的四格宽度与偏移等于规定值；130 个模型文件都在；all_pass 为真",
    "inject": "六个候选（含真响应本身）各给出原有 20 项与新的 16 个读数；S2_injections.json 写出",
    "S4": "S4_summary.json 与 IDN-S1_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "inject": run_inject}
for _k, (_lo, _hi) in enumerate(chunks()):
    STEPS["M_{:02d}".format(_k + 1)] = functools.partial(run_models, _k)
    EXPECT["M_{:02d}".format(_k + 1)] = "第 {} 到 {} 个模型重新生成的样本给回记录的宽度，并读出 16 个读数".format(_lo + 1, _hi)
STEPS["S4"] = run_s4

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
