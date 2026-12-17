# -*- coding: utf-8 -*-
"""Does a muon's stored direction follow its curvature error?  Measured in the CMS full simulation.  (probe; CPU)

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  Ziqing 2026-12-04: "verify the cause first".

What is being verified.  On data (probes/2026-12-03_displaced_charmonium, dc_width.py) the J/psi peak is wider when the
two muons bend away from each other than when they bend towards each other, by up to 19% in the core width.  The
hypothesis written there: the stored direction of a muon is the direction at the beam line, extrapolated with the
MEASURED curvature from a radius r_p at which the fit knows the direction best, so an error of the curvature rotates
the stored direction,
    d(phi) = KB r_p d(q / pT) ,        KB = 0.011392 GeV / cm  (3.8 T, B along +z).
One number fitted to ten points of the data gave r_p = 12.1 +- 0.2 cm.  Nothing in that test looked at a single muon.
The full simulation has, for every reconstructed muon, the generated and the reconstructed pT, eta and phi, so the
relation can be read muon by muon, with no pair, no mass and no fit of a response.

Sample.  D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1 (CMS Open Data record 12353, DYJetsToLL, 2012 simulation; one
row per reconstructed muon matched to a generated muon; manifest: 14,421,045 rows).  Read only.
Selection (each with its reason):
    evt_gen_category == 1 and gen_status == 1    muons of a mu+mu- final state: prompt, so the generated direction at
                                                 production IS the direction at the beam line (a displaced muon's is not);
    charge_match == 1                            the sign of the curvature is defined;
    |dxy| < 0.05 cm and 0 < dxyErr < 10 cm       the muon has a global track (the open-data files store dxy only then:
                                                 the population of the data's pairs "with a decay point") and is prompt;
    gen pT >= 5 GeV, |gen eta| < 2.4.
Quantities per muon:  dc = q (1 / pT_reco - 1 / pT_gen)  [1/GeV],   dphi = phi_reco - phi_gen folded to (-pi, pi].
Bins: generated pT (edges 5, 8, 10, 13, 17, 22, 30, 40, 50, 70, 100 GeV) times |generated eta| (four classes of 0.6
for the table, eight of 0.3 for the map used by fd_predict.py).
Estimator (decided before any run).  In each bin the core of dc is kept, |dc - median| < 2.5 sigma68(dc): a cut on the
independent variable does not bias a regression slope, a cut on the dependent variable would.  The core is split into
16 groups of equal numbers ordered in dc; the slope b is the least-squares line through (mean dc, MEDIAN dphi) of the
groups: the median makes it insensitive to large-angle scatters and mismatches.  r_p = b / KB.  Control: ordinary
least squares on the same core.  Errors: delete-one jackknife over 20 groups of events (event_index mod 20).
Also read: the reference point of the stored direction.  If phi were given at the closest approach to the detector
axis instead of to the beam line, then  q pT dphi / KB = x0 cos(phi) + y0 sin(phi)  with (x0, y0) the simulated beam
spot (about 0.24, 0.39 cm in the 2012 simulation, from memory).  Read on muons of 20 to 60 GeV.
Also read (secondary): does a SYSTEMATIC curvature offset rotate the direction too?  Cells of (eta, phi), muons of 30
to 60 GeV; the cell means of dc and dphi, their phi-structure only (row means removed); slope across cells, corrected
for the cells' own statistical noise.  A distortion that is itself a parabola along the track moves the curvature and
leaves the direction at the beam line alone, so this slope need not be r_p.

Known answers (written before any run; a failure stops the script before the readings are printed):
  KF1  the file: 14,421,045 rows in the eight shards, 14,017,760 of them with pass_dxy == 1 (manifest).
  KF2  synthetic, on the bin 22-30 GeV, |eta| < 0.6: dphi is replaced by a permutation of itself (which destroys any
       relation) plus KB x 7 cm x dc: the estimator returns 7 cm within 3 of its errors and within 3%; with the
       permutation alone it returns 0 within 3 of its errors and within 0.3 cm.
  KF3  sign and units against the back-of-envelope fit (fd_expect.py): pairs (d phi0, d kappa) drawn from its
       covariance at 10 GeV, dc = - d kappa / KB, give its own r_p (11.11 cm) within 2%.
Predictions (written 2026-12-04 before any run, with the back-of-envelope fit fd_expect.json as the expectation):
  PF1 (0.80)  |eta| < 0.6, every pT bin from 8 to 30 GeV: the slope is positive and more than 5 of its errors from zero.
  PF2 (0.60)  |eta| < 0.6: r_p lies inside the back-of-envelope band (eta = 0, interpolated in ln pT at the bin's mean
              pT) in at least 5 of the 7 bins between 8 and 50 GeV.
  PF3 (0.70)  |eta| < 0.6: r_p(40-50 GeV) / r_p(8-10 GeV) > 1.5  (back-of-envelope: 2.5).
  PF4 (0.55)  |eta| < 1.2, 8 to 22 GeV (the J/psi's muons): the pair-weighted mean of r_p over the four pT bins and the
              two |eta| classes lies between 9 and 16 cm  (data, one effective number: 12.1 +- 0.2 cm).
  PF5 (0.60)  linearity: in the bins of PF1 the slope through the 8 central groups and the slope through the 8 outer
              groups differ by less than 15% of the full slope.
  PF6 (0.50)  |eta| 1.8-2.4, 8 to 22 GeV: r_p differs from the |eta| < 0.6 value at the same pT by more than 25%
              (either way; the back-of-envelope fit has no endcap).
  PF7 (0.70)  the reference point: |x0| and |y0| both below 0.03 cm (the stored direction refers to the beam line).
  PF8 (0.50)  the systematic slope across cells, phi-structure only, |eta| < 1.2: below half of the within-bin slope of
              the same muons (30 to 60 GeV).
usage: python -B fd_measure.py -> fd_measure.json, fd_measure_maps.npz, log_measure.txt     (FD_SMOKE=1: first shard only)
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np

import fd_expect as E

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1"
SMOKE = os.environ.get("FD_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
SEED = 880401 if SMOKE else 20261801
KB = E.KB
PT_EDGES = np.array([5.0, 8.0, 10.0, 13.0, 17.0, 22.0, 30.0, 40.0, 50.0, 70.0, 100.0])
ETA4 = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
ETA8 = np.linspace(0.0, 2.4, 9)
NG, NQ, CORE = 20, 16, 2.5
Q68 = (0.158655, 0.841345)
wrap = lambda f: (f + math.pi) % (2.0 * math.pi) - math.pi


def s68(x):
    q = np.quantile(x, Q68)
    return 0.5 * float(q[1] - q[0])


def load(log):
    files = sorted(glob.glob(os.path.join(DATA, "part-*.npz")))
    if SMOKE:
        files = files[:1]
    keep = {k: [] for k in ("pt", "eta", "phi", "q", "dc", "dphi", "eps", "grp", "dxy", "npv")}
    flow = {k: 0 for k in ("rows", "pass_dxy", "mumu", "status1", "charge_match", "global_track", "global_and_prompt", "kinematics", "kinematics_and_prompt")}
    for f in files:
        z = np.load(f)
        n = z["gen_pt"].size
        flow["rows"] += n
        flow["pass_dxy"] += int(z["pass_dxy"].sum())
        s = z["evt_gen_category"] == 1
        flow["mumu"] += int(s.sum())
        s &= z["gen_status"] == 1
        flow["status1"] += int(s.sum())
        s &= z["charge_match"] == 1
        flow["charge_match"] += int(s.sum())
        dxy, dxe = z["dxy"], z["dxyErr"]
        s &= (np.abs(dxy) < 50.0) & (dxe > 0.0) & (dxe < 10.0)
        flow["global_track"] += int(s.sum())
        flow["global_and_prompt"] += int((s & (np.abs(dxy) < 0.05)).sum())
        gpt, geta = z["gen_pt"], z["gen_eta"]
        s &= (gpt >= PT_EDGES[0]) & (gpt < PT_EDGES[-1]) & (np.abs(geta) < 2.4)
        flow["kinematics"] += int(s.sum())
        flow["kinematics_and_prompt"] += int((s & (np.abs(dxy) < 0.05)).sum())
        gpt, geta, gphi = gpt[s], geta[s], z["gen_phi"][s]
        rpt, rphi, q = z["reco_pt"][s], z["reco_phi"][s], z["gen_charge"][s].astype(np.float64)
        keep["pt"].append(gpt.astype(np.float32))
        keep["eta"].append(geta.astype(np.float32))
        keep["phi"].append(gphi.astype(np.float32))
        keep["q"].append(q.astype(np.int8))
        keep["dc"].append((q * (1.0 / rpt - 1.0 / gpt)).astype(np.float32))
        keep["dphi"].append(wrap(rphi - gphi).astype(np.float32))
        keep["eps"].append((rpt / gpt - 1.0).astype(np.float32))
        keep["grp"].append((z["event_index"][s] % NG).astype(np.int8))
        keep["dxy"].append(dxy[s].astype(np.float32))
        keep["npv"].append(z["PV_npvs"][s].astype(np.int16))
        log("  %s: %d rows, %d selected" % (os.path.basename(f), n, int(s.sum())))
    A = {k: np.concatenate(v) for k, v in keep.items()}
    prompt = np.abs(A["dxy"]) < 0.05                    # the selection of the docstring; the rest is kept for one control only
    return {k: v[prompt] for k, v in A.items()}, {k: v[~prompt] for k, v in A.items()}, flow


def groups(dc):
    """Core of dc and the index of each core row's group (NQ groups of equal numbers ordered in dc)."""
    med, s = float(np.median(dc)), s68(dc)
    core = np.abs(dc - med) < CORE * s
    edges = np.quantile(dc[core], np.linspace(0.0, 1.0, NQ + 1))
    gi = np.clip(np.searchsorted(edges, dc[core], side="right") - 1, 0, NQ - 1)
    return core, gi, s


def line(xs, ys):
    xc = xs - xs.mean()
    return float(np.sum(xc * (ys - ys.mean())) / np.sum(xc * xc))


def profile(x, y, idx, drop=None, grp=None):
    xs, ys = np.empty(NQ), np.empty(NQ)
    for k in range(NQ):
        i = idx[k] if drop is None else idx[k][grp[idx[k]] != drop]
        xs[k], ys[k] = x[i].mean(), np.median(y[i])
    return xs, ys


def measure(dc, dphi, grp, eps=None, pt=None, want_profile=False):
    """The slope of dphi on dc in one bin (main: line through the groups' medians) with its jackknife error."""
    core, gi, s_dc = groups(dc)
    x, y, g = dc[core].astype(np.float64), dphi[core].astype(np.float64), grp[core]
    idx = [np.flatnonzero(gi == k) for k in range(NQ)]
    xs, ys = profile(x, y, idx)
    b = line(xs, ys)
    jk = np.array([line(*profile(x, y, idx, drop=j, grp=g)) for j in range(NG)])
    err = math.sqrt((NG - 1) / NG * np.sum((jk - jk.mean()) ** 2))
    inner = slice(NQ // 4, NQ - NQ // 4)
    outer = np.r_[0:NQ // 4, NQ - NQ // 4:NQ]
    xc = x - x.mean()
    b_ols = float(np.sum(xc * (y - y.mean())) / np.sum(xc * xc))
    resid = y - b * x
    out = {"n": int(dc.size), "n_core": int(core.sum()), "slope_rad_GeV": b, "slope_error": err, "r_p_cm": b / KB, "r_p_error_cm": err / KB,
           "r_p_ols_cm": b_ols / KB, "r_p_inner_cm": line(xs[inner], ys[inner]) / KB, "r_p_outer_cm": line(xs[outer], ys[outer]) / KB,
           "sigma68_dc_per_GeV": s_dc, "sigma68_dphi_rad": s68(y), "sigma68_dphi_independent_rad": s68(resid),
           "correlation_core": float(np.corrcoef(x, y)[0, 1])}
    if eps is not None:
        out["sigma68_relative_pT"] = s68(eps)
    if pt is not None:
        out["mean_pT_GeV"] = float(pt.mean())
    if want_profile:
        out["profile_dc"] = xs.tolist()
        out["profile_dphi_median"] = ys.tolist()
    return out


def band_at(expect, pt):
    """The back-of-envelope band at eta = 0, interpolated in ln pT."""
    pts = [p for p in E.PT if ("eta0.0_pt%g" % p) in expect["table"]]
    lo = np.interp(math.log(pt), np.log(pts), [expect["table"]["eta0.0_pt%g" % p]["r_p_band_cm"][0] for p in pts])
    hi = np.interp(math.log(pt), np.log(pts), [expect["table"]["eta0.0_pt%g" % p]["r_p_band_cm"][1] for p in pts])
    mid = np.interp(math.log(pt), np.log(pts), [expect["table"]["eta0.0_pt%g" % p]["r_p_cm"] for p in pts])
    return float(lo), float(mid), float(hi)


def main():
    t0 = time.time()
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    def save(out):
        json.dump(out, open(os.path.join(HERE, "fd_measure%s.json" % TAG), "w", encoding="utf-8"), indent=1)
        open(os.path.join(HERE, "log_measure%s.txt" % TAG), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    out = {"label": "probe, sandbox; full simulation, not a result", "smoke": SMOKE, "seed": SEED, "KB_GeV_per_cm": KB,
           "pt_edges": PT_EDGES.tolist(), "core_cut_in_sigma68": CORE, "groups": NQ}
    rng = np.random.default_rng(SEED)
    expect = json.load(open(os.path.join(HERE, "fd_expect.json"), encoding="utf-8"))
    log("reading the full-simulation muons ...")
    M, REST, flow = load(log)
    out["cut_flow"] = flow
    log("cut flow: " + ", ".join("%s %d" % kv for kv in flow.items()) + "   (%.0f s)" % (time.time() - t0))
    aeta = np.abs(M["eta"])

    # ---- known answers
    KA = {}
    if not SMOKE:
        KA["KF1"] = {"rows": flow["rows"], "pass_dxy": flow["pass_dxy"], "pass": bool(flow["rows"] == 14421045 and flow["pass_dxy"] == 14017760)}
        log("KF1  rows %d (manifest 14,421,045), pass_dxy %d (manifest 14,017,760) -> %s" % (flow["rows"], flow["pass_dxy"], KA["KF1"]["pass"]))
    s = (M["pt"] >= 22.0) & (M["pt"] < 30.0) & (aeta < 0.6)
    dc, dphi, grp = M["dc"][s], M["dphi"][s], M["grp"][s]
    perm = dphi[rng.permutation(dphi.size)]
    a = measure(dc, (perm.astype(np.float64) + KB * 7.0 * dc.astype(np.float64)).astype(np.float32), grp)
    z = measure(dc, perm, grp)
    KA["KF2"] = {"injected_7_cm": [a["r_p_cm"], a["r_p_error_cm"]], "injected_0_cm": [z["r_p_cm"], z["r_p_error_cm"]],
                 "pass": bool(abs(a["r_p_cm"] - 7.0) < 3 * a["r_p_error_cm"] and abs(a["r_p_cm"] / 7.0 - 1.0) < 0.03
                              and abs(z["r_p_cm"]) < 3 * z["r_p_error_cm"] and abs(z["r_p_cm"]) < 0.3)}
    log("KF2  synthetic on %d muons: injected 7 cm -> %.3f +- %.3f cm ; injected 0 -> %+.3f +- %.3f cm -> %s"
        % (dc.size, a["r_p_cm"], a["r_p_error_cm"], z["r_p_cm"], z["r_p_error_cm"], KA["KF2"]["pass"]))
    r = [l[1] for l in E.LAYERS]
    sig = np.array([l[2] for l in E.LAYERS])
    planes = [(l[1], l[3]) for l in E.LAYERS] + [(p[1], p[2]) for p in E.PASSIVE]
    C = E.fit_covariance(r, sig, planes, 10.0)
    draw = rng.multivariate_normal(np.zeros(2), C[1:, 1:], size=400000)
    t = measure((-draw[:, 1] / KB).astype(np.float32), draw[:, 0].astype(np.float32), rng.integers(0, NG, 400000).astype(np.int8))
    rp_toy = expect["table"]["eta0.0_pt10"]["r_p_cm"]
    KA["KF3"] = {"estimated_cm": t["r_p_cm"], "error_cm": t["r_p_error_cm"], "expected_cm": rp_toy, "pass": bool(abs(t["r_p_cm"] / rp_toy - 1.0) < 0.02)}
    log("KF3  draws from the back-of-envelope covariance at 10 GeV: %.3f +- %.3f cm, expected %.3f -> %s" % (t["r_p_cm"], t["r_p_error_cm"], rp_toy, KA["KF3"]["pass"]))
    out["known_answers"] = KA
    if not all(v["pass"] for v in KA.values()):
        log("a known answer is not met: the readings are not made")
        save(out)
        return

    # ---- the table: four |eta| classes x ten pT bins
    table = []
    log("\n|eta| class | pT bin [GeV] |       n | <pT> | r_p [cm] +- err | OLS | inner / outer | dpT/pT s68 | s68(dphi) [1e-4] | independent [1e-4] | corr | envelope band")
    for ie in range(4):
        for ip in range(PT_EDGES.size - 1):
            s = (aeta >= ETA4[ie]) & (aeta < ETA4[ie + 1]) & (M["pt"] >= PT_EDGES[ip]) & (M["pt"] < PT_EDGES[ip + 1])
            if int(s.sum()) < (1500 if SMOKE else 3000):
                continue
            m = measure(M["dc"][s], M["dphi"][s], M["grp"][s], M["eps"][s], M["pt"][s], want_profile=True)
            m.update({"abs_eta": [float(ETA4[ie]), float(ETA4[ie + 1])], "pt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])]})
            lo, mid, hi = band_at(expect, m["mean_pT_GeV"])
            m["envelope_eta0"] = [lo, mid, hi]
            table.append(m)
            log("  %.1f-%.1f | %5.0f-%-5.0f | %7d | %5.1f | %6.2f +- %.2f | %6.2f | %6.2f / %6.2f | %.4f | %6.3f | %6.3f | %+.3f | %5.1f [%5.1f, %5.1f]"
                % (ETA4[ie], ETA4[ie + 1], PT_EDGES[ip], PT_EDGES[ip + 1], m["n"], m["mean_pT_GeV"], m["r_p_cm"], m["r_p_error_cm"], m["r_p_ols_cm"], m["r_p_inner_cm"], m["r_p_outer_cm"],
                   m["sigma68_relative_pT"], 1e4 * m["sigma68_dphi_rad"], 1e4 * m["sigma68_dphi_independent_rad"], m["correlation_core"], mid, lo, hi))
    out["table"] = table

    # ---- the map for fd_predict.py: eight |eta| classes x ten pT bins
    shape = (ETA8.size - 1, PT_EDGES.size - 1)
    maps = {k: np.full(shape, np.nan) for k in ("r_p_cm", "r_p_error_cm", "sigma_rel_pt", "sigma_dphi_independent", "n", "mean_pt")}
    for ie in range(shape[0]):
        for ip in range(shape[1]):
            s = (aeta >= ETA8[ie]) & (aeta < ETA8[ie + 1]) & (M["pt"] >= PT_EDGES[ip]) & (M["pt"] < PT_EDGES[ip + 1])
            if int(s.sum()) < (800 if SMOKE else 1500):
                continue
            m = measure(M["dc"][s], M["dphi"][s], M["grp"][s], M["eps"][s], M["pt"][s])
            for k, v in (("r_p_cm", m["r_p_cm"]), ("r_p_error_cm", m["r_p_error_cm"]), ("sigma_rel_pt", m["sigma68_relative_pT"]),
                         ("sigma_dphi_independent", m["sigma68_dphi_independent_rad"]), ("n", m["n"]), ("mean_pt", m["mean_pT_GeV"])):
                maps[k][ie, ip] = v
    np.savez(os.path.join(HERE, "fd_measure_maps%s.npz" % TAG), eta_edges=ETA8, pt_edges=PT_EDGES, **maps)
    log("\nmap (eight |eta| classes x ten pT bins) of r_p [cm]:")
    for ie in range(shape[0]):
        log("  |eta| %.1f-%.1f: " % (ETA8[ie], ETA8[ie + 1]) + " ".join("%6.1f" % v for v in maps["r_p_cm"][ie]))

    # ---- controls on one population: |eta| < 1.2, 10 to 22 GeV
    base = (aeta < 1.2) & (M["pt"] >= 10.0) & (M["pt"] < 22.0)
    ctrl = {}
    for name, s in (("all", base), ("positive charge", base & (M["q"] > 0)), ("negative charge", base & (M["q"] < 0)),
                    ("eta > 0", base & (M["eta"] > 0)), ("eta < 0", base & (M["eta"] < 0)),
                    ("|dxy| < 0.002 cm", base & (np.abs(M["dxy"]) < 0.002)), ("|dxy| 0.002-0.005 cm", base & (np.abs(M["dxy"]) >= 0.002) & (np.abs(M["dxy"]) < 0.005)),
                    ("|dxy| 0.005-0.05 cm", base & (np.abs(M["dxy"]) >= 0.005)),
                    ("at most 15 vertices", base & (M["npv"] <= 15)), ("more than 15 vertices", base & (M["npv"] > 15))):
        m = measure(M["dc"][s], M["dphi"][s], M["grp"][s])
        ctrl[name] = {"n": m["n"], "r_p_cm": m["r_p_cm"], "r_p_error_cm": m["r_p_error_cm"]}
        log("control %-24s n %8d   r_p %6.2f +- %.2f cm" % (name, m["n"], m["r_p_cm"], m["r_p_error_cm"]))
    rb = (np.abs(REST["eta"]) < 1.2) & (REST["pt"] >= 10.0) & (REST["pt"] < 22.0)
    if int(rb.sum()) >= 800:
        m = measure(REST["dc"][rb], REST["dphi"][rb], REST["grp"][rb])
        ctrl["|dxy| >= 0.05 cm (outside the selection)"] = {"n": m["n"], "r_p_cm": m["r_p_cm"], "r_p_error_cm": m["r_p_error_cm"]}
        log("control %-24s n %8d   r_p %6.2f +- %.2f cm" % ("|dxy| >= 0.05 cm", m["n"], m["r_p_cm"], m["r_p_error_cm"]))
        both = {k: np.concatenate([M[k][base], REST[k][rb]]) for k in ("dc", "dphi", "grp")}
        m = measure(both["dc"], both["dphi"], both["grp"])
        ctrl["global track, no prompt cut"] = {"n": m["n"], "r_p_cm": m["r_p_cm"], "r_p_error_cm": m["r_p_error_cm"]}
        log("control %-24s n %8d   r_p %6.2f +- %.2f cm" % ("no prompt cut", m["n"], m["r_p_cm"], m["r_p_error_cm"]))
    out["controls_abs_eta_below_1.2_pt_10_22"] = ctrl

    # ---- the reference point of the stored direction
    s = (M["pt"] >= 20.0) & (M["pt"] < 60.0)
    y = (M["q"][s] * M["pt"][s].astype(np.float64) * M["dphi"][s] / KB)
    f, g = M["phi"][s].astype(np.float64), M["grp"][s]
    ok = np.abs(y - np.median(y)) < 5.0 * s68(y)
    A = np.stack([np.ones(int(ok.sum())), np.cos(f[ok]), np.sin(f[ok])], axis=1)
    coef = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    jk = np.array([np.linalg.lstsq(A[g[ok] != j], y[ok][g[ok] != j], rcond=None)[0] for j in range(NG)])
    cerr = np.sqrt((NG - 1) / NG * np.sum((jk - jk.mean(axis=0)) ** 2, axis=0))
    out["reference_point"] = {"n": int(ok.sum()), "constant_cm": [float(coef[0]), float(cerr[0])], "x0_cm": [float(coef[1]), float(cerr[1])], "y0_cm": [float(coef[2]), float(cerr[2])],
                              "expected_if_referred_to_the_detector_axis_cm": [0.244, 0.393]}
    log("\nreference point (20-60 GeV, %d muons): q pT dphi / KB = %+.4f +- %.4f  + (%+.4f +- %.4f) cos(phi) + (%+.4f +- %.4f) sin(phi)  [cm]"
        % (int(ok.sum()), coef[0], cerr[0], coef[1], cerr[1], coef[2], cerr[2]))

    # ---- secondary: does a systematic curvature offset rotate the direction?  cells of (eta, phi), 30 to 60 GeV
    NE, NP = 24, 48
    s = (M["pt"] >= 30.0) & (M["pt"] < 60.0)
    dc, dphi, eta, phi = M["dc"][s].astype(np.float64), M["dphi"][s].astype(np.float64), M["eta"][s], M["phi"][s]
    ok = (np.abs(dc - np.median(dc)) < 3.0 * s68(dc)) & (np.abs(dphi - np.median(dphi)) < 5.0 * s68(dphi))
    dc, dphi, eta, phi = dc[ok], dphi[ok], eta[ok], phi[ok]
    ie = np.clip(((eta + 2.4) / 4.8 * NE).astype(np.int64), 0, NE - 1)
    ip = np.clip(((phi + math.pi) / (2 * math.pi) * NP).astype(np.int64), 0, NP - 1)
    cell = ie * NP + ip
    n = np.bincount(cell, minlength=NE * NP).astype(np.float64)
    mc = np.bincount(cell, weights=dc, minlength=NE * NP) / np.maximum(n, 1)
    mf = np.bincount(cell, weights=dphi, minlength=NE * NP) / np.maximum(n, 1)
    rc, rf = dc - mc[cell], dphi - mf[cell]
    vcc = np.bincount(cell, weights=rc * rc, minlength=NE * NP) / np.maximum(n - 1, 1) / np.maximum(n, 1)        # noise of the cell means
    vcf = np.bincount(cell, weights=rc * rf, minlength=NE * NP) / np.maximum(n - 1, 1) / np.maximum(n, 1)
    within = float(np.sum(rc * rf) / np.sum(rc * rc))
    MC, MF, N = mc.reshape(NE, NP), mf.reshape(NE, NP), n.reshape(NE, NP)
    VCC, VCF = vcc.reshape(NE, NP), vcf.reshape(NE, NP)
    centre = -2.4 + (np.arange(NE) + 0.5) * 4.8 / NE
    sysm = {}
    for name, rows in (("abs_eta_below_1.2", np.abs(centre) < 1.2), ("abs_eta_1.2_to_2.4", np.abs(centre) >= 1.2)):
        good = rows[:, None] & (N >= 200)
        for label, c, f_ in (("all", MC, MF), ("phi_structure_only", MC - np.nanmean(np.where(N >= 200, MC, np.nan), axis=1, keepdims=True),
                                                MF - np.nanmean(np.where(N >= 200, MF, np.nan), axis=1, keepdims=True))):
            cc, ff = c[good], f_[good]
            if label == "all":
                cc, ff = cc - cc.mean(), ff - ff.mean()
            num, den = np.mean(cc * ff) - np.mean(VCF[good]), np.mean(cc * cc) - np.mean(VCC[good])
            boot = []
            for _ in range(200):
                j = rng.integers(0, cc.size, cc.size)
                boot.append((np.mean(cc[j] * ff[j]) - np.mean(VCF[good][j])) / (np.mean(cc[j] * cc[j]) - np.mean(VCC[good][j])))
            sysm[name + "__" + label] = {"cells": int(good.sum()), "rms_cell_mean_dc_per_GeV": float(math.sqrt(np.mean(cc * cc))), "rms_noise_dc_per_GeV": float(math.sqrt(np.mean(VCC[good]))),
                                          "slope_cm": float(num / den / KB), "slope_error_cm": float(np.std(boot) / KB)}
            log("systematic slope %-22s %-20s cells %4d   rms offset %.2e (noise %.2e) per GeV   slope %7.2f +- %.2f cm"
                % (name, label, int(good.sum()), math.sqrt(np.mean(cc * cc)), math.sqrt(np.mean(VCC[good])), num / den / KB, np.std(boot) / KB))
    sysm["within_cell_slope_cm"] = within / KB
    log("within-cell slope of the same muons (ordinary least squares): %.2f cm" % (within / KB))
    out["systematic"] = sysm

    # ---- the predictions
    T = {}
    b06 = [m for m in table if m["abs_eta"][0] == 0.0]
    sel = [m for m in b06 if 8.0 <= m["pt"][0] and m["pt"][1] <= 30.0]
    T["PF1"] = {"slopes_in_errors": [m["r_p_cm"] / m["r_p_error_cm"] for m in sel], "hit": bool(all(m["r_p_cm"] > 5 * m["r_p_error_cm"] for m in sel))}
    sel = [m for m in b06 if 8.0 <= m["pt"][0] and m["pt"][1] <= 50.0]
    inside = [bool(m["envelope_eta0"][0] <= m["r_p_cm"] <= m["envelope_eta0"][2]) for m in sel]
    T["PF2"] = {"inside": inside, "hit": bool(sum(inside) >= 5)}
    lo = [m for m in b06 if m["pt"] == [8.0, 10.0]]
    hi = [m for m in b06 if m["pt"] == [40.0, 50.0]]
    if lo and hi:
        T["PF3"] = {"ratio": hi[0]["r_p_cm"] / lo[0]["r_p_cm"], "hit": bool(hi[0]["r_p_cm"] / lo[0]["r_p_cm"] > 1.5)}
    else:
        T["PF3"] = {"ratio": None, "hit": False, "note": "a bin is absent (smoke)"}
    sel = [m for m in table if m["abs_eta"][1] <= 1.2 and 8.0 <= m["pt"][0] and m["pt"][1] <= 22.0]
    mean = float(np.average([m["r_p_cm"] for m in sel], weights=[m["n"] for m in sel])) if sel else float("nan")
    T["PF4"] = {"weighted_mean_cm": mean, "bins": len(sel), "hit": bool(len(sel) == 8 and 9.0 <= mean <= 16.0)}
    sel = [m for m in b06 if 8.0 <= m["pt"][0] and m["pt"][1] <= 30.0]
    dev = [abs(m["r_p_inner_cm"] - m["r_p_outer_cm"]) / abs(m["r_p_cm"]) for m in sel]
    T["PF5"] = {"relative_differences": dev, "hit": bool(len(dev) > 0 and max(dev) < 0.15)}
    dif = []
    for m in table:
        if m["abs_eta"][0] == 1.8 and 8.0 <= m["pt"][0] and m["pt"][1] <= 22.0:
            ref = [x for x in b06 if x["pt"] == m["pt"]]
            if ref:
                dif.append(m["r_p_cm"] / ref[0]["r_p_cm"] - 1.0)
    T["PF6"] = {"relative_differences": dif, "hit": bool(len(dif) > 0 and all(abs(d) > 0.25 for d in dif))}
    rp = out["reference_point"]
    T["PF7"] = {"x0_cm": rp["x0_cm"][0], "y0_cm": rp["y0_cm"][0], "hit": bool(abs(rp["x0_cm"][0]) < 0.03 and abs(rp["y0_cm"][0]) < 0.03)}
    ss = sysm["abs_eta_below_1.2__phi_structure_only"]["slope_cm"]
    T["PF8"] = {"systematic_cm": ss, "within_cm": sysm["within_cell_slope_cm"], "hit": bool(abs(ss) < 0.5 * abs(sysm["within_cell_slope_cm"]))}
    out["predictions"] = T
    log("")
    for k, v in T.items():
        log("%s  %s   %s" % (k, "hit " if v["hit"] else "MISS", json.dumps({a: b for a, b in v.items() if a != "hit"})[:230]))
    out["wall_s"] = time.time() - t0
    log("done in %.0f s" % out["wall_s"])
    save(out)


if __name__ == "__main__":
    main()
