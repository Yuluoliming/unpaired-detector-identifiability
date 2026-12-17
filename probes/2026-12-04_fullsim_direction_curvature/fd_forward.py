# -*- coding: utf-8 -*-
"""Does "the stored direction follows the momentum error" close the J/psi group rows of step two?  (probe; GPU)

Label: probe, sandbox; my check (Fable).  The model of record is NOT changed: the term lives in a subclass of the
chain, the fields of record are read from disk, and every refit here is a variant.  Numbers not to be quoted.

Question.  fd_measure.py: in the full simulation the stored phi of a muon follows its curvature error,
    delta phi = q KB r_p delta(1 / pT) + (an independent part),     r_p = 7 to 28 cm (maps over pT and |eta|).
Measured before this script was written (3,000,000 pairs of the J/psi pool): the kernel of the model smears phi
(4.2e-4 rad per muon) but NOT along its momentum response; the same regression on the kernel's pairs gives
-0.03 +- 0.02 cm.  The correlation exists in the simulation the kernel was learned from and is absent in the model.
Step two on data (ds_apply.py, run eps_n2.0) leaves, in the J/psi group rows:
    rows "mu- one phi bin above" (D > 0)   data - model  +0.209 +- 0.064 MeV,   variance data / model 1.0342
    rows "mu- one phi bin below" (D < 0)                 -0.295 +- 0.071 MeV,                         0.9406
    rows "same phi bin"                                  +0.001 +- 0.029 MeV,                         1.0000
    chi2 of the 60 group variance rows 909.6, of the 60 group mean rows 75.7.
Does the missing term, with the simulation's lever arm and nothing fitted, account for these?

The term (sandbox).  For each muon, rho = the random part of the model's momentum response (1 / pT_rec =
(1 + response) / pT_gen), and
    delta phi(mu+) = + KB r_p(pT, |eta|) rho+ / pT+ ,     delta phi(mu-) = - KB r_p rho- / pT-     (generated pT, eta)
    D' = D_rec + delta phi(mu-) - delta phi(mu+)      enters the mass through cos D';
    the phi row of each muon is taken from (generated phi + delta phi)      [the cache's rows use the generated phi].
r_p from fd_measure_maps.npz (|eta| class, linear in ln pT between the bins' mean pT); nothing is tuned.
Which part of the response turns the direction in data is not known; three drivers:
    sim    rho = r - c                the kernel's random part (what the full simulation shows); the extra smearing
                                      K (r - c) that data need does not turn the direction
    all    rho = (1 + K)(r - c)       every random momentum error turns the direction
    weak   rho = (r - c) / (1 + K)    stands in for "the extra smearing is independent of the fit error": the
                                      asymmetry of the variance is then diluted by (1 + K)^2 instead of (1 + K)
The systematic fields (E, O, L) do not turn the direction (fd_measure.py: cell offsets of the curvature do not
carry the fit's lever arm).  Not added to the Z chain: there KB r_p pT sin(D) / m^2 is about 3e-4 (my estimate,
not measured).
Controls (forward only): "mass only" (rows as cached), "rows only" (mass not rotated), "shrunk" (the kernel's own
direction noise scaled down so that the total variance of D is unchanged; the main runs put the term on top),
"x0.88" (lever arm x 12.14 / 13.82: the size the data's ten points of dc_width.json ask for, relative to
fd_predict.json).

Readings.  (a) forward: the rows at the fields of record (ds_apply_fields.npz, eps_n2.0), term off and on, same data
rows and weights; (b) refit: step two rerun with the term on (Z rows + J/psi rows; solver, priors, windows of
nd_step2.py; model weight x eps as in ds_apply.py).  For the drivers that depend on K the phi rows are assigned once,
at the fields of record.
    "asymmetry" = ln(variance data / model) of the rows above minus that of the rows below
                  (record: ln(1.0342 / 0.9406) = 0.0949; from the rows' chi2 its error is about 0.003)
    "split"     = mean residual of the rows above minus that of the rows below (record +0.504 +- 0.096 MeV)

Known answers (written before the run):
  KW1  term off, fields of record: the J/psi chi2 (430.636, 75.689, 909.580) within 0.02 each, the three class
       residuals within 0.001 MeV, the variance ratios within 1e-4 (sums on the GPU are not bit-reproducible).
  KW2  rows recomputed from the generated phi with no rotation equal the cached rows for every pair.
  KW3  term on with the lever arm set to zero: the three chi2 equal those of "off" to 1e-9 (relative).
  KW4  a constant lever arm of 7 cm: the regression of (D' - D_rec) on -KB (rho- / pT- + rho+ / pT+) over the pool,
       D' read back from the cos D' that enters the mass, returns 7 cm to 1e-6 (sign and algebra of cos D').
  KW5  refit with the term off reproduces the run of record: the 40 estimates within 1e-4 posterior errors.
Written before the run (2026-12-04; probability):
  PW1  (0.80)  forward, sim: in the model the rows above get wider and the rows below narrower; the asymmetry the
               term induces lies between 0.080 and 0.120.
  PW2  (0.65)  induced asymmetry: all > sim > weak, and "all" exceeds the record's 0.0949 by more than 0.0064.
  PW3  (0.55)  forward, sim: chi2 of the group variance rows falls from 909.6 to below 250.
  PW4  (0.60)  refit, sim: chi2 of the group variance rows below 150; variance ratio of the same-bin rows within
               0.005 of 1.
  PW5  (0.60)  forward, sim: the split falls by 0.10 to 0.40 MeV (the model's rows above move up against those
               below: the selection on the measured pT favours muons measured high, and the term gives them more
               weight in the mass when D > 0; pairs measured high also open up and cross a phi-bin edge more often).
  PW6  (0.50)  refit, sim: |split| below 0.30 MeV, and chi2 of the group mean rows below 75.7.
  PW7  (0.60)  refit, sim against the record: K averaged over the four bins with |eta| < 1.2 falls by 0.002 to 0.012
               (the pairs with D > 0 are the majority, so the term widens the model on average).
  PW8  (0.60)  refit, sim against the record: every scale within 0.5 posterior errors; mean of the eight L within 1 MeV.
  PW9  (0.65)  refit: of the three drivers, "all" leaves the largest chi2 of the group variance rows.
  PW10 (0.50)  forward: "rows only" gives less than half of the split change of "sim", "mass only" more than half.
usage: python -B fd_forward.py -> fd_forward.json     (NC_SMOKE=1: the small pools, wiring only)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
DS = os.path.join(PROBES, "2026-12-03_decay_point_selection")
STEP2 = os.path.join(PROBES, "2026-12-03_network_step2_data")
for _p in (STEP2, os.path.join(PROBES, "2026-12-03_displaced_charmonium"), DS):
    sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("ND_STAGE", "none")
import nd_step2 as ND  # noqa: E402
import nd_vtx_run as VR  # noqa: E402
import ds_pass as P  # noqa: E402
import ds_apply as DA  # noqa: E402
from fd_predict import lookup  # noqa: E402

S2, DEV, F64, CHUNK, NE, NP = ND.S2, ND.DEV, ND.F64, ND.CHUNK, ND.NE, ND.NP
KB = 0.011392
SMOKE = ND.SMOKE
TAG = "_smoke" if SMOKE else ""
INNER = [2, 3, 4, 5]
T64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=DEV)
wrap_t = lambda a: torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


class Chain3(S2.Chain2):
    """Chain2 plus the sandbox term: the stored direction of each muon follows its momentum error."""

    def __init__(self, path, maps):
        super().__init__(path)
        z = np.load(path)
        f = lambda k: np.asarray(z[k], dtype=np.float64)
        pg_p, pg_n, cd = f("pg_p"), f("pg_n"), f("cdphi")
        self.d_gen_np = (pg_n - pg_p + math.pi) % (2.0 * math.pi) - math.pi          # phi(mu-) - phi(mu+), generated
        self.sgn_np = np.where(self.d_gen_np >= 0, 1.0, -1.0)
        self.d_rec_np = self.sgn_np * np.arccos(np.clip(cd, -1.0, 1.0))              # the kernel's opening angle
        self.pg_p, self.pg_n = T64(pg_p), T64(pg_n)
        self.gpt_np = {s: f("gpt_" + s) for s in "pn"}
        self.lever_np = {s: lookup(maps, "r_p_cm", self.gpt_np[s], np.abs(f("eg_" + s))) for s in "pn"}
        row = z["row"].astype(np.int64)
        self.row0 = torch.as_tensor(row, device=DEV)
        self.iep = torch.as_tensor(row // (NP * NE * NP), device=DEV)
        self.ien = torch.as_tensor((row // NP) % NE, device=DEV)
        self.mode, self.rotate_mass = "off", True
        self.set_lever()
        self.set_shrink()

    def set_lever(self, factor=1.0, constant=None):
        """lev = KB r_p / pT per muon [rad per unit of rho]; constant: one lever arm [cm] for every muon."""
        for s in "pn":
            rp = self.lever_np[s] * factor if constant is None else np.full(self.n, float(constant))
            setattr(self, "lev_" + s, T64(KB * rp / self.gpt_np[s]))

    def set_shrink(self, f=1.0):
        """cos and sin of the base angle D_gen + f (D_rec - D_gen); f = 1 keeps the kernel's own direction noise."""
        if f == 1.0:
            cd = self.cdphi
            self.cos_a, self.sin_a = cd, T64(self.sgn_np) * torch.sqrt(torch.clamp(1.0 - cd * cd, min=0.0))
        else:
            a = self.d_gen_np + f * (self.d_rec_np - self.d_gen_np)
            self.cos_a, self.sin_a = T64(np.cos(a)), T64(np.sin(a))

    def rho(self, vals, sl, k, s):
        """The part of the momentum response of muon s that turns its direction, by the driver."""
        g = (lambda a: a) if sl is None else (lambda a: a[sl])
        rho = g(getattr(self, "r_" + s)) - g(getattr(self, "c_" + s))
        if vals is not None and self.mode in ("all", "weak"):
            K = vals[4 * k + 2]
            rho = torch.where(g(getattr(self, "corr_" + s)), rho * (1.0 + K) if self.mode == "all" else rho / (1.0 + K), rho)
        return rho

    def rotation(self, vals=None, sl=None):
        """delta phi of the positive and of the negative muon [rad]."""
        g = (lambda a: a) if sl is None else (lambda a: a[sl])
        return g(self.lev_p) * self.rho(vals, sl, 0, "p"), -g(self.lev_n) * self.rho(vals, sl, 1, "n")

    def rows(self, x=None):
        """Row of every pair: generated phi plus the rotation at the fields x (no rotation when the term is off)."""
        out = torch.empty(self.n, dtype=torch.int64, device=DEV)
        jbin = lambda ph: torch.clamp(torch.floor((ph + math.pi) / (math.pi / 6.0)).to(torch.int64), 0, NP - 1)
        with torch.no_grad():
            for a in range(0, self.n, CHUNK):
                sl = slice(a, min(a + CHUNK, self.n))
                fp, fn = self.pg_p[sl], self.pg_n[sl]
                if self.mode != "off":
                    dp, dn = self.rotation(None if x is None else self.gather(x, sl), sl)
                    fp, fn = wrap_t(fp + dp), wrap_t(fn + dn)
                out[sl] = ((self.iep[sl] * NP + jbin(fp)) * NE + self.ien[sl]) * NP + jbin(fn)
        return out

    def cos_d(self, vals=None, sl=None):
        g = (lambda a: a) if sl is None else (lambda a: a[sl])
        dp, dn = self.rotation(vals, sl)
        dl = dn - dp
        return g(self.cos_a) * torch.cos(dl) - g(self.sin_a) * torch.sin(dl)

    def mass(self, vals=None, sl=None):
        if self.mode == "off" or not self.rotate_mass:
            return super().mass(vals, sl)
        g = (lambda a: a) if sl is None else (lambda a: a[sl])
        p = []
        for k, s in enumerate("pn"):
            r = g(getattr(self, "r_" + s))
            if vals is None:
                rp = r
            else:
                E, O, K, L = vals[4 * k:4 * k + 4]
                c = g(getattr(self, "c_" + s))
                rp = torch.where(g(getattr(self, "corr_" + s)),
                                 c + (1.0 + K) * (r - c) + E + g(getattr(self, "fo_" + s)) * O - L * g(getattr(self, "ipt_" + s)), r)
            p.append(g(getattr(self, "gpt_" + s)) / (1.0 + rp))
        p1, p2 = p
        mm = ND.C.M_MU * ND.C.M_MU
        e1 = torch.sqrt(p1 * p1 * g(self.ch_p) ** 2 + mm)
        e2 = torch.sqrt(p2 * p2 * g(self.ch_n) ** 2 + mm)
        return torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (self.cos_d(vals, sl) + g(self.sh_p) * g(self.sh_n))), min=0.0))


def repoint(B):
    """Point the block at the chain's current rows; the valid rows and the groups stay those of the term-off chain."""
    lut = torch.full((ND.NBIN,), -1, dtype=torch.int64, device=DEV)
    lut[B.tb] = torch.arange(B.nrow, device=DEV)
    B.rid = lut[B.ch.bin]
    B.gid = torch.where(B.rid >= 0, B.grp[torch.clamp(B.rid, min=0)], torch.full_like(B.rid, -1))


def configure(B, x, mode, rows=True, mass=True, lever=1.0, constant=None, shrink=1.0):
    ch = B.ch
    ch.mode, ch.rotate_mass = mode, mass
    ch.set_lever(lever, constant)
    ch.set_shrink(shrink)
    ch.bin = ch.rows(x) if (rows and mode != "off") else ch.row0
    repoint(B)


def reading(B, x, d):
    """chi2 of the three row classes of the block and the class residuals, at the fields x."""
    chi = B.chi2(B.stats(x), d)
    cl = VR.classes(B, x, d)
    a, b = cl["mu_minus_one_bin_above"], cl["mu_minus_one_bin_below"]
    return {"chi2": chi, "classes": cl, "split_MeV": a["mean_residual_MeV"] - b["mean_residual_MeV"],
            "split_error_MeV": math.hypot(a["mean_residual_error_MeV"], b["mean_residual_error_MeV"]),
            "asymmetry": math.log(a["variance_data_over_model"] / b["variance_data_over_model"])}


def line(name, r):
    c = r["classes"]
    f = lambda k: "%+.3f +- %.3f MeV, %.4f" % (c[k]["mean_residual_MeV"], c[k]["mean_residual_error_MeV"], c[k]["variance_data_over_model"])
    return ("%-12s chi2 J [phi rows, group means, group variances] %.1f %.1f %.1f ; same %s | above %s | below %s ; split %+.3f MeV ; asymmetry %+.4f"
            % (name, *r["chi2"], f("same_phi_bin"), f("mu_minus_one_bin_above"), f("mu_minus_one_bin_below"), r["split_MeV"], r["asymmetry"]))


def pool_regression(ch, const_cm):
    """KW4: slope [cm] of (D' - D_rec) on -KB (rho- / pT- + rho+ / pT+), D' read back from cos D'."""
    ch.mode, ch.rotate_mass = "sim", True
    ch.set_lever(constant=const_cm)
    ch.set_shrink(1.0)
    sxy = sxx = 0.0
    with torch.no_grad():
        for a in range(0, ch.n, CHUNK):
            sl = slice(a, min(a + CHUNK, ch.n))
            cd0 = ch.cdphi[sl]
            ok = (cd0.abs() < 0.9999)                                   # away from D = 0 and pi, where arccos loses digits
            sg = T64(ch.sgn_np[sl])
            d0 = sg * torch.arccos(torch.clamp(cd0, -1.0, 1.0))
            d1 = sg * torch.arccos(torch.clamp(ch.cos_d(None, sl), -1.0, 1.0))
            u = -KB * ((ch.r_n[sl] - ch.c_n[sl]) / ch.gpt_n[sl] + (ch.r_p[sl] - ch.c_p[sl]) / ch.gpt_p[sl])
            small = ok & ((d0.abs() - (d1 - d0).abs()) > 1e-3)          # the rotation does not carry D across zero
            sxy += float(torch.sum((u * (d1 - d0))[small]))
            sxx += float(torch.sum((u * u)[small]))
    return sxy / sxx


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe, sandbox; the model of record is not changed; data readings are not results", "smoke": SMOKE,
           "forward": {}, "refit": {}, "known_answers": {}}
    maps = dict(np.load(os.path.join(HERE, "fd_measure_maps.npz")))
    rec = json.load(open(os.path.join(DS, "ds_apply.json"), encoding="utf-8"))
    fields = np.load(os.path.join(DS, "ds_apply_fields%s.npz" % TAG))
    x0 = T64(fields["eps_n2p0"])
    # ---- the chain with the model weight x eps (ds_apply.py, run "eps")
    path = ND.NJ.RES["J"]["cache"]
    chain = Chain3(path, maps)
    net, sc = P.load_net(os.path.join(DS, "ds_pass_net.pt"))
    k = DA.model_kinematics(path)
    eps = DA.eps_net(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"])
    w_np = chain.w.cpu().numpy() * eps
    chain.w = chain.w * T64(eps)
    lev = np.concatenate([chain.lever_np["p"], chain.lever_np["n"]])
    ww = np.concatenate([w_np, w_np])
    out["pool"] = {"pairs": chain.n, "lever_arm_cm_weighted_mean": float((ww * lev).sum() / ww.sum()),
                   "lever_arm_cm_quantiles_5_50_95": [float(v) for v in np.quantile(lev, [0.05, 0.5, 0.95])]}
    log("pool: %d pairs ; lever arm from the maps: weighted mean %.2f cm, quantiles 5/50/95%% %s"
        % (chain.n, out["pool"]["lever_arm_cm_weighted_mean"], " ".join("%.1f" % v for v in out["pool"]["lever_arm_cm_quantiles_5_50_95"])))
    # the kernel's own direction noise against its momentum response (the observation quoted in the docstring)
    u = -KB * ((k["rn"] - np.asarray(np.load(path)["c_n"], float)) / k["ptn"] + (k["rp"] - np.asarray(np.load(path)["c_p"], float)) / k["ptp"])
    dk = chain.d_rec_np - chain.d_gen_np
    s = (np.abs(chain.d_gen_np) > 0.02) & (np.abs(chain.d_gen_np) < 3.0) & (np.abs(u) < np.quantile(np.abs(u), 0.98))
    uc, dc = u[s] - u[s].mean(), dk[s] - dk[s].mean()
    slope = float((uc * dc).sum() / (uc * uc).sum())
    serr = float(np.sqrt(((dc - slope * uc) ** 2).mean() / (uc * uc).sum()))
    var_ker = float((w_np[s] * dc * dc).sum() / w_np[s].sum())
    out["kernel"] = {"slope_cm": slope, "slope_error_cm": serr, "pairs": int(s.sum()), "sd_of_the_kernels_direction_noise_per_pair_rad": math.sqrt(var_ker)}
    log("kernel: slope of its own (D_rec - D_gen) on the momentum response %.3f +- %.3f cm (%d pairs) ; sd of D_rec - D_gen %.2e rad"
        % (slope, serr, int(s.sum()), math.sqrt(var_ker)))
    # ---- KW2, KW4 (need no block)
    same = bool(torch.equal(chain.rows(None), chain.row0))
    out["known_answers"]["KW2"] = {"rows_equal_for_every_pair": same, "pass": same}
    got = pool_regression(chain, 7.0)
    out["known_answers"]["KW4"] = {"slope_cm": got, "pass": bool(abs(got - 7.0) < 1e-6)}
    log("KW2: rows from the generated phi equal the cached rows -> %s ; KW4: injected 7 cm, read back %.8f cm -> %s" % (same, got, abs(got - 7.0) < 1e-6))
    chain.mode = "off"
    chain.set_lever()
    # ---- blocks and data rows (term off: the rows, weights and groups of the run of record)
    bz = ND.BlockD("Z")
    bj = ND.BlockD("J", chain=chain, var="_rule")
    dz, dj = bz.data(2), bj.data(2)
    # the shrink factor of the control: total variance of D unchanged (driver sim, the maps' lever arms)
    chain.mode = "sim"
    num = den = 0.0
    with torch.no_grad():
        for a in range(0, chain.n, CHUNK):
            sl = slice(a, min(a + CHUNK, chain.n))
            dp, dn = chain.rotation(None, sl)
            num += float(torch.sum(chain.w[sl] * (dn - dp) ** 2))
            den += float(torch.sum(chain.w[sl]))
    chain.mode = "off"
    shrink = math.sqrt(max(1.0 - (num / den) / var_ker, 0.0))
    out["pool"].update({"sd_of_the_rotation_per_pair_rad": math.sqrt(num / den), "shrink_factor": shrink})
    log("rotation (sim): sd of D' - D_rec %.2e rad per pair ; shrink factor of the control %.4f" % (math.sqrt(num / den), shrink))

    # ---- forward readings at the fields of record
    plan = [("off", dict(mode="off")), ("zero", dict(mode="sim", constant=0.0)), ("sim", dict(mode="sim")), ("all", dict(mode="all")), ("weak", dict(mode="weak")),
            ("mass only", dict(mode="sim", rows=False)), ("rows only", dict(mode="sim", mass=False)), ("shrunk", dict(mode="sim", shrink=shrink)),
            ("x0.88", dict(mode="sim", lever=12.14 / 13.82))]
    if SMOKE:
        plan = plan[:3] + plan[5:7]
    F = out["forward"]
    for name, kw in plan:
        configure(bj, x0, **kw)
        F[name] = reading(bj, x0, dj)
        F[name]["pairs_whose_row_changed"] = int((chain.bin != chain.row0).sum())
        log("forward " + line(name, F[name]) + " ; rows changed for %d pairs   (%.0f s)" % (F[name]["pairs_whose_row_changed"], time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "fd_forward%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    off = F["off"]
    ind = lambda n: off["asymmetry"] - F[n]["asymmetry"]              # what the term adds to the model
    dsp = lambda n: off["split_MeV"] - F[n]["split_MeV"]
    for n in F:
        if n != "off":
            F[n]["induced_asymmetry"], F[n]["split_change_MeV"] = ind(n), dsp(n)
    log("forward, induced asymmetry (record's residual %.4f): %s" % (off["asymmetry"], " ; ".join("%s %+.4f" % (n, ind(n)) for n in F if n != "off")))
    log("forward, fall of the split (record's %.3f MeV): %s" % (off["split_MeV"], " ; ".join("%s %+.3f" % (n, dsp(n)) for n in F if n != "off")))

    # ---- refits
    rplan = [("off", dict(mode="off")), ("sim", dict(mode="sim")), ("all", dict(mode="all")), ("weak", dict(mode="weak"))]
    if SMOKE:
        rplan = rplan[:2]
    Rf = out["refit"]
    its = int(os.environ.get("ND_ITERS", "60"))
    for name, kw in rplan:
        configure(bj, x0, **kw)
        x, s_ = ND.run([bz, bj], [dz, dj], "refit " + name, log, iters=its, verbose=False)
        r = reading(bj, x, dj)
        r.update({"chi2_Z": s_["chi2"][0], "est": s_["est"], "sd": s_["sd"], "iterations": s_["iterations"], "reached_the_stop_line": s_["reached_the_stop_line"]})
        Rf[name] = r
        log("refit   " + line(name, r) + " ; Z %s ; it %d   (%.0f s)" % (" ".join("%.1f" % v for v in s_["chi2"][0]), s_["iterations"], time.time() - t0))
        json.dump(out, open(os.path.join(HERE, "fd_forward%s.json" % TAG), "w", encoding="utf-8"), indent=1)
        del x
        torch.cuda.empty_cache()
    configure(bj, x0, mode="off")

    # ---- known answers and predictions (not in the smoke: small pools, reduced plan)
    KA = out["known_answers"]
    rel = max(abs(a - b) / max(abs(b), 1e-300) for a, b in zip(F["zero"]["chi2"], off["chi2"]))
    KA["KW3"] = {"largest_relative_difference": rel, "pass": bool(rel < 1e-9)}
    log("KW3: lever arm zero against off, largest relative difference of the three chi2 %.1e -> %s" % (rel, rel < 1e-9))
    if not SMOKE:
        rr, rc = rec["runs"]["eps_n2.0"], rec["classes"]["eps_n2.0"]
        dchi = [abs(a - b) for a, b in zip(off["chi2"], rr["chi2"][1])]
        dres = max(abs(off["classes"][c]["mean_residual_MeV"] - rc[c]["mean_residual_MeV"]) for c in rc)
        dvar = max(abs(off["classes"][c]["variance_data_over_model"] - rc[c]["variance_data_over_model"]) for c in rc)
        KA["KW1"] = {"chi2_differences": dchi, "largest_residual_difference_MeV": dres, "largest_variance_ratio_difference": dvar,
                     "pass": bool(max(dchi) < 0.02 and dres < 1e-3 and dvar < 1e-4)}
        e_s, sd_s = np.array(rr["est"]), np.array(rr["sd"])
        ka5 = float(np.max(np.abs(np.array(Rf["off"]["est"]) - e_s) / sd_s))
        KA["KW5"] = {"largest_difference_in_posterior_errors": ka5, "pass": bool(ka5 < 1e-4)}
        log("KW1: off against the record: chi2 differences %s, residuals %.1e MeV, variance ratios %.1e -> %s ; KW5: refit off against the record %.1e posterior errors -> %s"
            % (" ".join("%.4f" % v for v in dchi), dres, dvar, KA["KW1"]["pass"], ka5, KA["KW5"]["pass"]))
        est = lambda n: np.array(Rf[n]["est"])
        mv = est("sim") - e_s
        cls = lambda r, c, f: r["classes"][c][f]
        va = lambda r, c: cls(r, c, "variance_data_over_model")
        wider = va(F["sim"], "mu_minus_one_bin_above") < va(off, "mu_minus_one_bin_above") and va(F["sim"], "mu_minus_one_bin_below") > va(off, "mu_minus_one_bin_below")
        cv = {n: Rf[n]["chi2"][2] for n in ("sim", "all", "weak")}
        Tst = {"PW1": {"induced_asymmetry_sim": ind("sim"), "rows_above_wider_and_below_narrower": bool(wider), "hit": bool(wider and 0.080 <= ind("sim") <= 0.120)},
               "PW2": {"induced_asymmetry_all_sim_weak": [ind("all"), ind("sim"), ind("weak")],
                       "hit": bool(ind("all") > ind("sim") > ind("weak") and ind("all") > 0.0949 + 0.0064)},
               "PW3": {"chi2_variance_rows_forward_sim": F["sim"]["chi2"][2], "hit": bool(F["sim"]["chi2"][2] < 250.0)},
               "PW4": {"chi2_variance_rows_refit_sim": cv["sim"], "same_bin_variance_ratio": va(Rf["sim"], "same_phi_bin"),
                       "hit": bool(cv["sim"] < 150.0 and abs(va(Rf["sim"], "same_phi_bin") - 1.0) < 0.005)},
               "PW5": {"fall_of_the_split_MeV": dsp("sim"), "hit": bool(0.10 <= dsp("sim") <= 0.40)},
               "PW6": {"split_refit_sim_MeV": Rf["sim"]["split_MeV"], "chi2_mean_rows": Rf["sim"]["chi2"][1],
                       "hit": bool(abs(Rf["sim"]["split_MeV"]) < 0.30 and Rf["sim"]["chi2"][1] < 75.7)},
               "PW7": {"K_inner_mean_move": float(mv[16:24][INNER].mean()), "hit": bool(-0.012 <= mv[16:24][INNER].mean() <= -0.002)},
               "PW8": {"scale_moves_in_errors": [float(v) for v in mv[0:8] / sd_s[0:8]], "L_mean_move_MeV": float(1e3 * mv[24:32].mean()),
                       "hit": bool(np.max(np.abs(mv[0:8] / sd_s[0:8])) < 0.5 and abs(1e3 * mv[24:32].mean()) < 1.0)},
               "PW9": {"chi2_variance_rows_refit": cv, "hit": bool(cv["all"] > max(cv["sim"], cv["weak"]))},
               "PW10": {"split_change_sim_rows_only_mass_only_MeV": [dsp("sim"), dsp("rows only"), dsp("mass only")],
                        "hit": bool(dsp("sim") > 0 and dsp("rows only") < 0.5 * dsp("sim") < dsp("mass only"))}}
        out["predictions"] = Tst
        out["moves_refit_minus_record"] = {n: {"scale_in_errors": [float(v) for v in (est(n) - e_s)[0:8] / sd_s[0:8]], "K": [float(v) for v in (est(n) - e_s)[16:24]],
                                               "K_in_errors": [float(v) for v in (est(n) - e_s)[16:24] / sd_s[16:24]], "L_MeV": [float(1e3 * v) for v in (est(n) - e_s)[24:32]],
                                               "L_in_errors": [float(v) for v in (est(n) - e_s)[24:32] / sd_s[24:32]],
                                               "largest_of_all_40_in_errors": float(np.max(np.abs((est(n) - e_s) / sd_s)))} for n in ("sim", "all", "weak")}
        for n, m in out["moves_refit_minus_record"].items():
            log("refit %-4s minus the record: scale [errors] %s | K %s | L [MeV] %s | largest of the 40: %.2f errors"
                % (n, " ".join("%+.2f" % v for v in m["scale_in_errors"]), " ".join("%+.4f" % v for v in m["K"]), " ".join("%+.2f" % v for v in m["L_MeV"]), m["largest_of_all_40_in_errors"]))
        log("predictions: " + json.dumps(Tst))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "fd_forward%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
