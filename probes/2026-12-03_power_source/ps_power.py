# -*- coding: utf-8 -*-
"""Where does a power above 1 come from?  The background share of the rows, and the family of the pT dependence.

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted; the data readings are not results.  GPU.

The joint training (../2026-12-03_network_joint) profiled the power p of the factor (pT/45)^p of the charge-odd field
and read 1.235 +- 0.063 (Z rows) and 1.167 +- 0.058 (Z and J/psi rows); the same profile reads LOW in a closed world
whose truth is 1.  A curvature bias gives exactly p = 1, so the reading asks for a cause.  Two things are tried here.

(1) Background that the model does not have.  A row's mean is the mean of all opposite-sign pairs in the window; the
    model has signal only.  The window mean of a smooth background does not follow the detector's shift, so a share
    f of background makes the row's modulation smaller by (1 - f); with one free offset per (eta+, eta-, delta-phi)
    group the constant part is absorbed and what is left is exactly this factor.  The model row becomes
        (1 - f_g) x (signal row),   f_g measured per offset group by ps_data.py
    (Z: k x same-sign / opposite-sign, k = 1.5, range 1.0 to 2.0; J/psi: a straight line through the side bands).
    The model's row variance is left as it is (the factor changes it by a few percent of a small term).
(2) The family.  "Letting the data fix p" fixes one number inside a family of pT dependences.  A second family with
    one number is tried, factor = (pT/45 + g) / (1 + g) ("a part that does not grow with pT"): g = 0 is p = 1, and
    at 45 GeV its local power is 1 / (1 + g).  If the data cannot tell the two families apart between 8 and 60 GeV,
    then what they say at 400 GeV is the family's, not the data's.

Stages (PS_STAGE):
  share  the share per group against the muons' pT; the data's and the model's mean pT per group
  world  closed world (truth: the simulated map, p = 1), NO noise, the power profile for
           plain    plain pseudo-rows, plain model
           dil_in   pseudo-rows times (1 - f), plain model      (what the data stage of the joint probe did)
           dil_both pseudo-rows times (1 - f), model times (1 - f)
  data   the data: the power profile with the plain model and with the diluted model (k = 1.5, 1.0, 2.0);
         the affine family profiled in g, plain and diluted (k = 1.5); the fields' size at p = 1, plain and diluted

Written before any run of this script and before looking at the shares (2026-12-03; probability):
  KD0       world, plain: the profiled power is 0.950 (Z only) and 0.979 (joint) within 0.005: nj_powerka2's values.
  KD1       world, dil_both: within 0.01 of KD0's two values.
  KD2       data, plain model: 1.2347 and 1.1669 within 0.003 (nj_data_run.json).
  PD5 (0.8) share: over the Z groups the background share falls with the muons' mean pT: the weighted slope of
            ln(1 - f) on ln(mean pT / 45) is positive.
  PD6 (0.6) share: the slope of ln(pT data / pT model) on ln(pT model / 45) over the Z groups is below 0.03 in size.
  PD1 (0.6) world, dil_in: the profiled power (Z only) is above KD0's by 0.03 to 0.15.
  PD2 (0.5) data, k = 1.5: the profiled power (Z only) falls by at least 0.05 from 1.235.
  PD3 (0.35) data, k = 1.5, shifted by the closed-world offset of five noise replicas (1 - 0.904 and 1 - 0.876): both
            readings within 2 of their errors of 1.
  PD4 (0.6) data, plain model, joint: the affine family's best chi2 + prior is within 2 of the power family's.
  PD7 (0.7) data, joint, p = 1: with the diluted model the rms of the centred E rises by 8 to 16 percent and that of
            the centred O by 1.5 to 4 percent.
usage: PS_STAGE=share|world|data python -B ps_power.py   (NC_SMOKE=1: the small pools, wiring only)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_network_joint"))
os.environ.setdefault("NJ_STAGE", "ka")
import nj_joint as NJ  # noqa: E402

GN, DEV, F64, NG = NJ.GN, NJ.DEV, NJ.F64, NJ.NG
NE, NP, NBIN = 8, 12, NJ.NBIN
STAGE = os.environ.get("PS_STAGE", "share")
SMOKE, TAG = NJ.SMOKE, NJ.TAG
ELL = 0.25 if not SMOKE else 0.176777
POWERS = (1.0, 1.3) if SMOKE else (0.6, 0.8, 1.0, 1.2, 1.4)
AFFINE = (0.0, -0.2) if SMOKE else (-0.3, -0.2, -0.1, 0.0, 0.1)
KEY = None


def group_key(bins):
    iep, jp, ien, jn = np.unravel_index(bins, (NE, NP, NE, NP))
    return (iep * NE + ien) * NP + (jn - jp) % NP


def agg(a):
    return np.bincount(group_key(np.arange(NBIN)), weights=a, minlength=NE * NE * NP)


def shares(k=1.5):
    """Background share per offset-group key: (Z, J/psi)."""
    d = np.load(os.path.join(HERE, "ps_data.npz"))
    fz = k * agg(d["z_ss"]) / np.maximum(agg(d["z_os"][0]), 1e-30)
    fj = 0.75 * (agg(d["j_lo"]) + agg(d["j_hi"])) / np.maximum(agg(d["j_os"][0]), 1e-30)
    return np.clip(fz, 0.0, 0.9), np.clip(fj, 0.0, 0.9)


class DBlock(NJ.Block):
    """A block whose model rows are a mixture, (1 - f_g) x signal + background constant inside the offset group,
    and whose charge-odd factor is  sign x |q pT/45|^p  ("power", p)  or  sign x (pT/45 + g)/(1 + g)  ("affine", g)."""

    def __init__(self, res, shape=("power", 1.0), **kw):
        super().__init__(res, power=1.0, **kw)
        kind, val = shape
        if (kind, val) not in (("power", 1.0), ("affine", 0.0), ("power_b", 1.0), ("power_e", 1.0)):
            for s in "pn":
                fo = getattr(self.ch, "fo_" + s)
                a = fo.abs()
                if kind == "power":
                    new = a ** val
                elif kind == "affine":
                    new = torch.where(a > 0, (a + val) / (1.0 + val), a)
                else:                                   # "power_b" / "power_e": the power only for muons in the barrel / in the end caps
                    inner = getattr(self.ch, "eta_" + s).abs() < 1.2
                    new = torch.where(inner if kind == "power_b" else ~inner, a ** val, a)
                setattr(self.ch, "fo_" + s, torch.sign(fo) * new)
        self.key = group_key(self.bins)
        self.keep = torch.ones(self.nrow, dtype=F64, device=DEV)

    def dilute(self, f_key):
        self.keep = torch.ones(self.nrow, dtype=F64, device=DEV) if f_key is None else torch.as_tensor(1.0 - f_key[self.key], dtype=F64, device=DEV)

    def rows(self, x, truth=False):
        return super().rows(x, truth) * self.keep

    def rows_and_jac(self, x):
        f, J = super().rows_and_jac(x)
        J.mul_(self.keep[:, None])
        return f * self.keep, J


def quad(vals, v):
    c2, c1, c0 = np.polyfit(np.array(vals, float), np.array(v, float), 2)
    at = float(-c1 / (2 * c2))
    return {"at": at, "sigma": float(1.0 / np.sqrt(c2)) if c2 > 0 else None, "min": float(np.polyval([c2, c1, c0], at))}


def profile(kind, vals, cases, t0, sizes_at=None):
    """cases: {name: dict(yz, wz, fz, yj, wj, fj)} -> {name: {"profile": {val: {...}}, "Z_only": quad, "joint": quad}}."""
    out = {n: {"profile": {}} for n in cases}
    for val in vals:
        bz, bj = DBlock("Z", (kind, val)), DBlock("J", (kind, val))
        for n, c in cases.items():
            bz.dilute(c["fz"])
            bj.dilute(c["fj"])
            x1, c1, p1, H1, _ = NJ.solve([bz], [c["yz"]], [c["wz"]], ELL)
            del H1
            x2, c2, p2, H2, _ = NJ.solve([bz, bj], [c["yz"], c["yj"]], [c["wz"], c["wj"]], ELL)
            del H2
            rec = {"Z_only": c1[0] + p1, "joint": c2[0] + c2[1] + p2, "joint_Z": c2[0], "joint_J": c2[1]}
            if sizes_at is not None and abs(val - sizes_at) < 1e-12:
                E, O = NJ.fields(x2)
                rec["rms_E_centred"], rec["rms_O_centred"] = float(np.sqrt(np.mean(GN.centred(E) ** 2))), float(np.sqrt(np.mean(GN.centred(O) ** 2)))
            out[n]["profile"]["%g" % val] = rec
            print("  %s %+.2f, %-8s: Z only %.1f ; joint %.1f (Z rows %.1f, J/psi rows %.1f)   (%.0f s)"
                  % (kind, val, n, rec["Z_only"], rec["joint"], c2[0], c2[1], time.time() - t0), flush=True)
            del x1, x2
        del bz, bj
        torch.cuda.empty_cache()
    if len(vals) >= 3:
        for n in cases:
            for key in ("Z_only", "joint"):
                out[n][key] = quad(vals, [out[n]["profile"]["%g" % v][key] for v in vals])
    return out


def base_blocks():
    bz, bj = DBlock("Z"), DBlock("J")
    return bz, bj


def stage_share():
    t0 = time.time()
    d = np.load(os.path.join(HERE, "ps_data.npz"))
    out = {"label": "probe, sandbox"}
    for res, os_, f in (("Z", d["z_os"], shares()[0]), ("J", d["j_os"], shares()[1])):
        B = DBlock(res)
        ch = B.ch
        acc = torch.zeros((3, NBIN), dtype=F64, device=DEV)
        with torch.no_grad():
            for sl in B.chunks():
                ws = ch.w[sl] * B.soft(B.mass(None, sl))
                for a, v in enumerate((ws, ws * ch.gpt_p[sl] / (1.0 + ch.rp0_p[sl]), ws * ch.gpt_n[sl] / (1.0 + ch.rp0_n[sl]))):
                    acc[a].index_add_(0, ch.bin[sl], v)
        mod = acc.cpu().numpy()
        n_d, n_m = agg(os_[0]), agg(mod[0])
        used = np.unique(B.key)
        pt_d = (agg(os_[1]) + agg(os_[2]))[used] / (2.0 * n_d[used])
        pt_m = (agg(mod[1]) + agg(mod[2]))[used] / (2.0 * n_m[used])
        w, fg = n_d[used], f[used]
        lx = np.log(pt_d / 45.0)
        slope_f = float(np.polyfit(lx, np.log(1.0 - fg), 1, w=np.sqrt(w))[0])
        slope_k = float(np.polyfit(np.log(pt_m / 45.0), np.log(pt_d / pt_m), 1, w=np.sqrt(w))[0])
        edges = np.quantile(np.repeat(pt_d, np.maximum((w / w.sum() * 20000).astype(int), 1)), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        table = []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (pt_d >= a) & (pt_d <= b)
            table.append({"pt_lo": float(a), "pt_hi": float(b), "groups": int(s.sum()), "share": float(np.sum(w[s] * fg[s]) / np.sum(w[s])),
                          "pt_data_over_model": float(np.sum(w[s] * pt_d[s] / pt_m[s]) / np.sum(w[s]))})
        out[res] = {"groups": int(used.size), "share_all": float(np.sum(w * fg) / np.sum(w)), "share_min": float(fg.min()), "share_max": float(fg.max()),
                    "slope_ln_keep_on_ln_pt": float(slope_f), "slope_ln_ptratio_on_ln_pt": float(slope_k), "by_pt": table,
                    "mean_pt_data": float(np.sum(w * pt_d) / np.sum(w)), "mean_pt_model": float(np.sum(w * pt_m) / np.sum(w))}
        print("%s: %d groups ; share of background %.4f on average (%.4f to %.4f) ; slope of ln(1 - f) on ln(pT) %+.4f ; slope of ln(pT data / model) on ln(pT) %+.4f"
              % (res, used.size, out[res]["share_all"], fg.min(), fg.max(), slope_f, slope_k))
        for r in table:
            print("   mean muon pT %5.1f to %5.1f GeV (%3d groups): share %.4f ; pT data / model %.4f" % (r["pt_lo"], r["pt_hi"], r["groups"], r["share"], r["pt_data_over_model"]))
        del B
        torch.cuda.empty_cache()
    out["tests"] = {"PD5": bool(out["Z"]["slope_ln_keep_on_ln_pt"] > 0), "PD6": bool(abs(out["Z"]["slope_ln_ptratio_on_ln_pt"]) < 0.03)}
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_share%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_world():
    t0 = time.time()
    fz, fj = shares()
    bz, bj = base_blocks()
    tz, tj = bz.rows(None, truth=True), bj.rows(None, truth=True)
    wz, wj = bz.weights(bz.var_d), bj.weights(bj.var_d)
    kz, kj = torch.as_tensor(1.0 - fz[bz.key], device=DEV), torch.as_tensor(1.0 - fj[bj.key], device=DEV)
    del bz, bj
    torch.cuda.empty_cache()
    cases = {"plain": dict(yz=tz, wz=wz, fz=None, yj=tj, wj=wj, fj=None),
             "dil_in": dict(yz=tz * kz, wz=wz, fz=None, yj=tj * kj, wj=wj, fj=None),
             "dil_both": dict(yz=tz * kz, wz=wz, fz=fz, yj=tj * kj, wj=wj, fj=fj)}
    out = {"label": "probe, sandbox; closed world, no noise", "ell": ELL, "truth_power": 1.0, "power": profile("power", POWERS, cases, t0)}
    if len(POWERS) >= 3:
        P = out["power"]
        for n in cases:
            print("  world, %-8s: power %.3f (Z only), %.3f (joint)" % (n, P[n]["Z_only"]["at"], P[n]["joint"]["at"]))
        d_in = P["dil_in"]["Z_only"]["at"] - P["plain"]["Z_only"]["at"]
        out["shift_by_dilution"] = {k: P["dil_in"][k]["at"] - P["plain"][k]["at"] for k in ("Z_only", "joint")}
        out["tests"] = {"KD0": bool(abs(P["plain"]["Z_only"]["at"] - 0.950) < 0.005 and abs(P["plain"]["joint"]["at"] - 0.979) < 0.005),
                        "KD1": bool(all(abs(P["dil_both"][k]["at"] - P["plain"][k]["at"]) < 0.01 for k in ("Z_only", "joint"))),
                        "PD1": bool(0.03 <= d_in <= 0.15)}
        print("  shift of the profiled power by the dilution: %+.3f (Z only), %+.3f (joint)" % (out["shift_by_dilution"]["Z_only"], out["shift_by_dilution"]["joint"]))
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_world%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_data():
    t0 = time.time()
    bz, bj = base_blocks()
    (yz, wz), (yj, wj) = bz.data(), bj.data()
    del bz, bj
    torch.cuda.empty_cache()
    base = dict(yz=yz, wz=wz, yj=yj, wj=wj)
    cases = {"plain": dict(base, fz=None, fj=None)}
    for k in (1.5, 1.0, 2.0):
        fz, fj = shares(k)
        cases["k%.1f" % k] = dict(base, fz=fz, fj=fj)
    out = {"label": "probe, sandbox; data readings are not results", "ell": ELL, "power": profile("power", POWERS, cases, t0, sizes_at=1.0)}
    out["affine"] = profile("affine", AFFINE, {n: cases[n] for n in ("plain", "k1.5")}, t0)
    if len(POWERS) >= 3:
        P, A = out["power"], out["affine"]
        for n in cases:
            print("  data, %-5s: power %.3f +- %.3f (Z only), %.3f +- %.3f (joint)" % (n, P[n]["Z_only"]["at"], P[n]["Z_only"]["sigma"], P[n]["joint"]["at"], P[n]["joint"]["sigma"]))
        for n in A:
            print("  data, %-5s: affine g %.3f +- %.3f (Z only), %.3f +- %.3f (joint) ; best chi2 + prior minus the power family's: %+.2f (Z only), %+.2f (joint)"
                  % (n, A[n]["Z_only"]["at"], A[n]["Z_only"]["sigma"], A[n]["joint"]["at"], A[n]["joint"]["sigma"],
                     A[n]["Z_only"]["min"] - P[n]["Z_only"]["min"], A[n]["joint"]["min"] - P[n]["joint"]["min"]))
        off = {"Z_only": 1.0 - 0.904, "joint": 1.0 - 0.876}
        sh = {k: (P["k1.5"][k]["at"] + off[k] - 1.0) / P["k1.5"][k]["sigma"] for k in off}
        s0, s1 = P["plain"]["profile"]["1"], P["k1.5"]["profile"]["1"]
        rE, rO = s1["rms_E_centred"] / s0["rms_E_centred"], s1["rms_O_centred"] / s0["rms_O_centred"]
        out["shifted_in_sigma"] = sh
        out["field_size_ratio_diluted_over_plain"] = {"E": rE, "O": rO}
        out["tests"] = {"KD2": bool(abs(P["plain"]["Z_only"]["at"] - 1.2347) < 0.003 and abs(P["plain"]["joint"]["at"] - 1.1669) < 0.003),
                        "PD2": bool(P["plain"]["Z_only"]["at"] - P["k1.5"]["Z_only"]["at"] >= 0.05),
                        "PD3": bool(all(abs(v) < 2 for v in sh.values())),
                        "PD4": bool(abs(A["plain"]["joint"]["min"] - P["plain"]["joint"]["min"]) < 2.0),
                        "PD7": bool(1.08 <= rE <= 1.16 and 1.015 <= rO <= 1.04)}
        print("  k = 1.5, shifted by the closed-world offset: %+.2f (Z only) and %+.2f (joint) errors from 1 ; fields diluted / plain: E %.3f, O %.3f" % (sh["Z_only"], sh["joint"], rE, rO))
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_data_run%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_world2():
    """Added after the data stage (2026-12-03).  The in-sample profile reads low with noise (nj_powerka2: 0.904 and
    0.876 for a truth of 1), and that offset was measured for the power family with the plain model only.  Here it is
    measured in the configuration of the data analysis and for BOTH families: closed world (truth p = 1, g = 0),
    pseudo-rows with background (k = 1.5), model with background, noise of the data's size, three replicas
    (seeds 20261330 + k for Z, 20261340 + k for J/psi) and one without noise.
    Written before the run (probability):
      KO1 (0.6) power, three replicas: the mean reading is within 0.05 of 0.904 (Z only) and of 0.876 (joint).
      PO1 (0.6) affine, joint: the replicas' mean g is between +0.03 and +0.20 (the profile reads "less than
                linear", as the power profile does).
      PO2 (0.5) data, k = 1.5, joint, each family shifted by its own offset: both families say "steeper than
                linear" by more than 2 of their errors (the error of the offset added in quadrature).
    """
    t0 = time.time()
    fz, fj = shares()
    bz, bj = base_blocks()
    kz, kj = torch.as_tensor(1.0 - fz[bz.key], device=DEV), torch.as_tensor(1.0 - fj[bj.key], device=DEV)
    tz, tj = bz.rows(None, truth=True) * kz, bj.rows(None, truth=True) * kj
    wz, wj = bz.weights(bz.var_d), bj.weights(bj.var_d)
    sz, sj = np.sqrt(bz.var_d + bz.var_m), np.sqrt(bj.var_d + bj.var_m)
    nz, nj = bz.nrow, bj.nrow
    del bz, bj
    torch.cuda.empty_cache()
    cases = {"no_noise": dict(yz=tz, wz=wz, fz=fz, yj=tj, wj=wj, fj=fj)}
    for k in range(1 if SMOKE else 3):
        cases["seed_%d" % k] = dict(yz=tz + torch.as_tensor(np.random.default_rng(20261330 + k).standard_normal(nz) * sz, device=DEV), wz=wz, fz=fz,
                                    yj=tj + torch.as_tensor(np.random.default_rng(20261340 + k).standard_normal(nj) * sj, device=DEV), wj=wj, fj=fj)
    out = {"label": "probe, sandbox; closed world with background in rows and model", "ell": ELL, "truth": {"power": 1.0, "affine": 0.0},
           "power": profile("power", POWERS, cases, t0), "affine": profile("affine", AFFINE, cases, t0)}
    if len(POWERS) >= 3:
        dat = json.load(open(os.path.join(HERE, "ps_data_run.json"), encoding="utf-8"))
        out["summary"], out["data_shifted"] = {}, {}
        for fam, truth in (("power", 1.0), ("affine", 0.0)):
            out["summary"][fam], out["data_shifted"][fam] = {}, {}
            for key in ("Z_only", "joint"):
                v = np.array([out[fam][n][key]["at"] for n in cases if n != "no_noise"])
                s = {"replicas": [float(x) for x in v], "mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(v.size)), "no_noise": out[fam]["no_noise"][key]["at"]}
                out["summary"][fam][key] = s
                d = dat[fam]["k1.5"][key]
                val, err = d["at"] + (truth - s["mean"]), float(np.hypot(d["sigma"], s["se"]))
                out["data_shifted"][fam][key] = {"raw": d["at"], "raw_sigma": d["sigma"], "shifted": val, "error": err, "from_truth_in_errors": (val - truth) / err}
                print("  %-6s %-6s: closed world %.3f +- %.3f (no noise %.3f, truth %g) ; data k = 1.5: %.3f +- %.3f -> shifted %.3f +- %.3f, %+.2f errors from %g"
                      % (fam, key, s["mean"], s["se"], s["no_noise"], truth, d["at"], d["sigma"], val, err, (val - truth) / err, truth))
        S, D = out["summary"], out["data_shifted"]
        out["tests"] = {"KO1": bool(abs(S["power"]["Z_only"]["mean"] - 0.904) < 0.05 and abs(S["power"]["joint"]["mean"] - 0.876) < 0.05),
                        "PO1": bool(0.03 <= S["affine"]["joint"]["mean"] <= 0.20),
                        "PO2": bool(D["power"]["joint"]["from_truth_in_errors"] > 2 and D["affine"]["joint"]["from_truth_in_errors"] < -2)}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_world2%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_split():
    """Added after ps_kmeasure.py showed that the soft-muon groups do NOT hold more background than the same-sign
    estimate (k = 1.5 confirmed by the mass shape).  The Z groups with soft muons are forward-backward pairs: both
    muons in the end caps.  So "a power above 1" may be a statement about end-cap muons only.  The power is profiled
    separately for muons with |eta| < 1.2 (the other region kept at 1) and for |eta| >= 1.2; model with background
    (k = 1.5).  Cases: closed world without noise, one noise replica (seeds 20261350, 20261351), the data.
    Written before the run (probability):
      KE1       closed world, no noise: both powers read within 0.08 of 1, Z only and joint.
      PE1 (0.5) data, Z only: the end-cap power reads at least 0.10 above the barrel power.
      PE2 (0.6) data, Z only: the barrel power is within 1.5 of its errors of its reading in the noise replica.
    """
    t0 = time.time()
    fz, fj = shares()
    bz, bj = base_blocks()
    kz, kj = torch.as_tensor(1.0 - fz[bz.key], device=DEV), torch.as_tensor(1.0 - fj[bj.key], device=DEV)
    tz, tj = bz.rows(None, truth=True) * kz, bj.rows(None, truth=True) * kj
    wz, wj = bz.weights(bz.var_d), bj.weights(bj.var_d)
    nz_ = torch.as_tensor(np.random.default_rng(20261350).standard_normal(bz.nrow) * np.sqrt(bz.var_d + bz.var_m), device=DEV)
    nj_ = torch.as_tensor(np.random.default_rng(20261351).standard_normal(bj.nrow) * np.sqrt(bj.var_d + bj.var_m), device=DEV)
    (yz, _), (yj, _) = bz.data(), bj.data()
    del bz, bj
    torch.cuda.empty_cache()
    cases = {"world_no_noise": dict(yz=tz, wz=wz, fz=fz, yj=tj, wj=wj, fj=fj),
             "world_noise": dict(yz=tz + nz_, wz=wz, fz=fz, yj=tj + nj_, wj=wj, fj=fj),
             "data": dict(yz=yz, wz=wz, fz=fz, yj=yj, wj=wj, fj=fj)}
    out = {"label": "probe, sandbox; data readings are not results", "ell": ELL,
           "barrel": profile("power_b", POWERS, cases, t0), "endcap": profile("power_e", POWERS, cases, t0)}
    if len(POWERS) >= 3:
        for reg in ("barrel", "endcap"):
            for n in cases:
                q = out[reg][n]
                print("  %-6s %-14s: %.3f +- %s (Z only), %.3f +- %s (joint)" % (reg, n, q["Z_only"]["at"], "%.3f" % q["Z_only"]["sigma"] if q["Z_only"]["sigma"] else "undefined",
                                                                             q["joint"]["at"], "%.3f" % q["joint"]["sigma"] if q["joint"]["sigma"] else "undefined"))
        b, e = out["barrel"], out["endcap"]
        sig_b = b["data"]["Z_only"]["sigma"] or float("inf")
        out["tests"] = {"KE1": bool(all(abs(out[r]["world_no_noise"][k]["at"] - 1.0) < 0.08 for r in ("barrel", "endcap") for k in ("Z_only", "joint"))),
                        "PE1": bool(e["data"]["Z_only"]["at"] - b["data"]["Z_only"]["at"] >= 0.10),
                        "PE2": bool(abs(b["data"]["Z_only"]["at"] - b["world_noise"]["Z_only"]["at"]) < 1.5 * sig_b)}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_split%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_where():
    """WHERE does the preference for a power above 1 sit?  Added after ps_kmeasure.py (the soft groups' background is
    what the same-sign estimate says) and ps_steps.py (steps on the reconstructed pT change the response by 1 percent).
    In the Z rows the muons' pT is a function of the pair's delta-eta, so the power is one comparison: the charge-odd
    modulation of wide pairs against that of close pairs.  That comparison is made here directly, without a family:
      1. fields at p = 1 (model with background, k = 1.5) trained on the J/psi rows and on the Z groups with mean
         muon pT of at least 38.9 GeV only ("out of sample"), and on all rows ("in sample");
      2. the model rows split into  base + (part made by E) + (part made by O);  per class of groups one amplitude
         a_O of the O part is fitted to the rows (E part kept at 1; with both free as a second reading);
         a_O = 1: the linear law holds.  A power p predicts a_O = (pT / 45)^(p - 1): 0.85, 0.91, 0.95 for p = 1.2 in
         the three lowest classes; background that the model lacks would give 1 - f.
      3. the fall of chi2 from p = 1 to p = 1.2 (joint fit, all rows), per class.
    Cases: closed world (truth p = 1, background in rows and model) without noise and with noise (seeds
    20261360 + k for Z, 20261370 + k for J/psi, k = 0, 1), and the data.  STAGE split was not run: it is superseded
    by this one (the barrel / end-cap split is a split in delta-eta as well).
    Written before the run (probability):
      KW1       closed world, no noise, out of sample: a_O within 0.05 of 1 in each of the six classes.
      PW3 (0.6) closed world, both noise replicas, out of sample: a_O within 0.08 of 1 in the two lowest classes.
      PW1 (0.6) data, out of sample: a_O of the class below 26 GeV is below 0.90.
      PW2 (0.5) data, out of sample: a_O of the class 26 to 32.7 GeV is below 0.95 (the deficit is not confined to
                the lowest class).
      PW4 (0.6) data: more than half of the fall of the Z rows' chi2 from p = 1 to p = 1.2 comes from the two
                classes below 32.7 GeV.
    """
    import math
    import ps_steps as ST
    t0 = time.time()
    fz, fj = shares()
    cls_key, _ = ST.class_of_key()
    k = np.arange(NE * NE * NP)
    kp, kn = k // (NE * NP), (k // NP) % NE
    absb = lambda i: np.where(i < 4, 3 - i, i - 4)                      # 0: |eta| < 0.6 ... 3: 1.8 to 2.4
    ap, an, same = absb(kp), absb(kn), (kp < 4) == (kn < 4)
    ec_p, ec_n = ap >= 2, an >= 2
    topo_key = np.where(same, np.where(ec_p | ec_n, 3, 4), np.where(ec_p & ec_n, 0, np.where(ec_p | ec_n, 1, 2)))
    TOPO = ("opposite sides, both in the end caps", "opposite sides, one in the end caps", "opposite sides, both in the barrel",
            "same side, at least one in the end caps", "same side, both in the barrel")
    NCL = len(ST.CLASSES)

    def labels(B):
        return torch.as_tensor(cls_key[B.key], device=DEV), torch.as_tensor(topo_key[B.key], device=DEV)

    bz, bj = base_blocks()
    bz.dilute(fz)
    bj.dilute(fj)
    cz, tz_ = labels(bz)
    (yz, wz), (yj, wj) = bz.data(), bj.data()
    train = (cz >= 3).to(F64)
    truth_z, truth_j = bz.rows(None, truth=True), bj.rows(None, truth=True)
    sz, sj = np.sqrt(bz.var_d + bz.var_m), np.sqrt(bj.var_d + bj.var_m)
    cases = {"world_no_noise": (truth_z, truth_j)}
    for q in range(1 if SMOKE else 2):
        cases["world_seed_%d" % q] = (truth_z + torch.as_tensor(np.random.default_rng(20261360 + q).standard_normal(bz.nrow) * sz, device=DEV),
                                      truth_j + torch.as_tensor(np.random.default_rng(20261370 + q).standard_normal(bj.nrow) * sj, device=DEV))
    cases["data"] = (yz, yj)
    f0 = bz.rows(None)
    pairs_cls = [float(np.sum(bz.s0d[(cz == i).cpu().numpy()])) for i in range(NCL)]

    def amplitudes(x, y):
        xe = x.clone()
        xe[NG:] = 0.0
        f_full, f_e = bz.rows(x), bz.rows(xe)
        r, ue, uo = bz.white(y - f0, wz), bz.white(f_e - f0, wz), bz.white(f_full - f_e, wz)
        res = {}
        for name, lab, n in (("class", cz, NCL), ("topology", tz_, len(TOPO))):
            lst = []
            for i in range(n):
                s = lab == i
                if int(s.sum()) < 20:
                    lst.append(None)
                    continue
                a, b, c = float(ue[s] @ ue[s]), float(ue[s] @ uo[s]), float(uo[s] @ uo[s])
                g1, g2 = float(ue[s] @ r[s]), float(uo[s] @ r[s])
                det = a * c - b * b
                rec = {"rows": int(s.sum()), "a_O": (g2 - b) / c, "a_O_err": 1.0 / math.sqrt(c), "size_E": a, "size_O": c,
                       "chi2_no_fields": float(r[s] @ r[s]), "chi2": float(torch.sum((r[s] - ue[s] - uo[s]) ** 2))}
                if a > 0 and det > 1e-9 * a * c:
                    rec["both_free"] = {"a_E": (c * g1 - b * g2) / det, "a_O": (a * g2 - b * g1) / det, "a_E_err": math.sqrt(c / det), "a_O_err": math.sqrt(a / det)}
                lst.append(rec)
            res[name] = lst
        return res

    out = {"label": "probe, sandbox; data readings are not results", "ell": ELL, "classes": [list(c) for c in ST.CLASSES], "topologies": list(TOPO),
           "pairs_per_class": pairs_cls, "train_classes": [3, 4, 5], "cases": {}}
    for n, (y1, y2) in cases.items():
        xo, _, _, H, _ = NJ.solve([bz, bj], [y1, y2], [wz * train, wj], ELL)
        del H
        xi, ci, pi, H, _ = NJ.solve([bz, bj], [y1, y2], [wz, wj], ELL)
        del H
        out["cases"][n] = {"out_of_sample": amplitudes(xo, y1), "in_sample": amplitudes(xi, y1), "p1": {"chi2_Z": ci[0], "chi2_J": ci[1], "prior": pi}}
        print("  %s (%.0f s)" % (n, time.time() - t0), flush=True)
        for mode in ("out_of_sample", "in_sample"):
            A = out["cases"][n][mode]["class"]
            print("     %-13s a_O by class: %s" % (mode, "  ".join("%.3f+-%.3f" % (v["a_O"], v["a_O_err"]) if v else "   -   " for v in A)), flush=True)
        del xo, xi
    del bz, bj, f0
    torch.cuda.empty_cache()
    if True:
        bz, bj = DBlock("Z", ("power", 1.2)), DBlock("J", ("power", 1.2))
        bz.dilute(fz)
        bj.dilute(fj)
        cz, _ = labels(bz)
        for n, (y1, y2) in cases.items():
            x2, c2, p2, H, _ = NJ.solve([bz, bj], [y1, y2], [wz, wj], ELL)
            del H
            rr = bz.white(y1 - bz.rows(x2), wz) ** 2
            by = [float(rr[cz == i].sum()) for i in range(NCL)]
            C = out["cases"][n]
            C["p1.2"] = {"chi2_Z": c2[0], "chi2_J": c2[1], "prior": p2, "chi2_Z_by_class": by}
            C["fall_by_class"] = [C["in_sample"]["class"][i]["chi2"] - by[i] if C["in_sample"]["class"][i] else None for i in range(NCL)]
            print("  %s: chi2 of the Z rows %.1f (p = 1) -> %.1f (p = 1.2) ; fall by class: %s" % (n, C["p1"]["chi2_Z"], c2[0], "  ".join("%+.1f" % v for v in C["fall_by_class"] if v is not None)), flush=True)
            del x2
        D_, W0 = out["cases"]["data"], out["cases"]["world_no_noise"]
        fall = [v for v in D_["fall_by_class"] if v is not None]
        aO = lambda C, i: C["out_of_sample"]["class"][i]["a_O"]
        out["tests"] = {"KW1": bool(all(abs(aO(W0, i) - 1.0) < 0.05 for i in range(NCL) if W0["out_of_sample"]["class"][i])),
                        "PW3": bool(all(abs(aO(out["cases"]["world_seed_%d" % q], i) - 1.0) < 0.08 for q in range(1 if SMOKE else 2) for i in (0, 1) if out["cases"]["world_seed_%d" % q]["out_of_sample"]["class"][i])),
                        "PW1": bool(D_["out_of_sample"]["class"][0] is not None and aO(D_, 0) < 0.90), "PW2": bool(D_["out_of_sample"]["class"][1] is not None and aO(D_, 1) < 0.95),
                        "PW4": bool(len(fall) == NCL and sum(fall) > 0 and (fall[0] + fall[1]) > 0.5 * sum(fall))}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_where%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_where2():
    """The amplitude of the O part by eta-configuration, with the scatter measured.  Added after stage "where":
    there the deficit sat in the class of groups below 26 GeV only (0.669 +- 0.109; the other five 0.98 to 1.06), and
    inside that class the rows with both muons in the end caps read 1.07 +- 0.19, which leaves the deficit to the
    rows with one muon at |eta| 0.6 to 1.2 and the other at 1.8 to 2.4 on the opposite side (by subtraction about
    0.49 +- 0.13).  Two closed-world replicas showed that for small sets of rows the scatter is larger than the
    quoted error (the error ignores that the predicted pattern itself is uncertain).  Here: out-of-sample fields as
    in "where"; partitions: the six classes, the twenty configurations (the two muons' |eta| classes of width 0.6,
    same or opposite sides), and the four mirror / charge halves of the configuration in question; cases: the data,
    the closed world without noise, and eight noise replicas (seeds 20261380 + k for Z, 20261390 + k for J/psi).
    "scatter" = the standard deviation of a reading over the eight replicas.
    Written before the run (probability):
      KX1       closed world, no noise: every configuration with at least 100 rows reads between 0.98 and 1.10.
      PX1 (0.6) data: the configuration 0.6-1.2 x 1.8-2.4, opposite sides, reads below 0.75.
      PX2 (0.5) that reading is more than 2.5 scatters below the replicas' mean, and its scatter is less than 1.5
                times the quoted error.
      PX3 (0.5) no other configuration with at least 100 rows is more than 2.5 scatters from the replicas' mean.
      PX4 (0.4) two configurations at the same pT (21 GeV): 0.6-1.2 x 1.8-2.4 opposite and 1.2-1.8 x 1.2-1.8
                opposite differ by more than 2 of their combined scatters -- which a law in pT alone cannot do.
      PX5 (0.5) the class below 26 GeV as a whole: the data's reading is more than 2.5 scatters below the
                replicas' mean.
    """
    import math
    import ps_steps as ST
    t0 = time.time()
    fz, fj = shares()
    cls_key, _ = ST.class_of_key()
    k = np.arange(NE * NE * NP)
    kp, kn = k // (NE * NP), (k // NP) % NE
    absb = lambda i: np.where(i < 4, 3 - i, i - 4)
    ap, an, same = absb(kp), absb(kn), (kp < 4) == (kn < 4)
    lo_, hi_ = np.minimum(ap, an), np.maximum(ap, an)
    pair_index = {(a, b): i for i, (a, b) in enumerate((a, b) for a in range(4) for b in range(a, 4))}
    conf_key = np.array([pair_index[(int(a), int(b))] * 2 + (0 if sm else 1) for a, b, sm in zip(lo_, hi_, same)])
    rng_ = ("0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4")
    CONF = ["%s x %s, %s" % (rng_[a], rng_[b], sd) for (a, b) in pair_index for sd in ("same side", "opposite sides")]
    HALF = {(5, 0): 0, (0, 5): 1, (2, 7): 2, (7, 2): 3}                 # (eta bin of mu+, eta bin of mu-)
    half_key = np.array([HALF.get((int(a), int(b)), -1) for a, b in zip(kp, kn)])
    HALVES = ["mu+ at +0.6..+1.2, mu- at -2.4..-1.8", "mu+ at -2.4..-1.8, mu- at +0.6..+1.2", "mu+ at -1.2..-0.6, mu- at +1.8..+2.4", "mu+ at +1.8..+2.4, mu- at -1.2..-0.6"]
    bz, bj = base_blocks()
    bz.dilute(fz)
    bj.dilute(fj)
    lab = lambda a: torch.as_tensor(a[bz.key], device=DEV)
    parts = {"class": (lab(cls_key), len(ST.CLASSES)), "configuration": (lab(conf_key), len(CONF)), "halves": (lab(half_key), 4)}
    (yz, wz), (yj, wj) = bz.data(), bj.data()
    train = (parts["class"][0] >= 3).to(F64)
    truth_z, truth_j = bz.rows(None, truth=True), bj.rows(None, truth=True)
    sz, sj = np.sqrt(bz.var_d + bz.var_m), np.sqrt(bj.var_d + bj.var_m)
    cases = {"data": (yz, yj), "world_no_noise": (truth_z, truth_j)}
    for q in range(2 if SMOKE else 8):
        cases["world_seed_%d" % q] = (truth_z + torch.as_tensor(np.random.default_rng(20261380 + q).standard_normal(bz.nrow) * sz, device=DEV),
                                      truth_j + torch.as_tensor(np.random.default_rng(20261390 + q).standard_normal(bj.nrow) * sj, device=DEV))
    f0 = bz.rows(None)
    s0d = torch.as_tensor(bz.s0d, device=DEV)
    info = {name: [{"rows": int((l == i).sum()), "pairs": float(s0d[l == i].sum())} for i in range(n)] for name, (l, n) in parts.items()}

    def amplitudes(x, y):
        xe = x.clone()
        xe[NG:] = 0.0
        f_full, f_e = bz.rows(x), bz.rows(xe)
        r, ue, uo = bz.white(y - f0, wz), bz.white(f_e - f0, wz), bz.white(f_full - f_e, wz)
        res = {}
        for name, (l, n) in parts.items():
            lst = []
            for i in range(n):
                s = l == i
                c = float(uo[s] @ uo[s]) if int(s.sum()) >= 20 else 0.0
                lst.append([(float(uo[s] @ r[s]) - float(ue[s] @ uo[s])) / c, 1.0 / math.sqrt(c)] if c > 0 else None)
            res[name] = lst
        return res

    out = {"label": "probe, sandbox; data readings are not results", "ell": ELL, "classes": [list(c) for c in ST.CLASSES], "configurations": CONF, "halves": HALVES,
           "info": info, "cases": {}}
    for n, (y1, y2) in cases.items():
        xo, _, _, H, _ = NJ.solve([bz, bj], [y1, y2], [wz * train, wj], ELL)
        del H
        out["cases"][n] = amplitudes(xo, y1)
        del xo
        print("  %-14s class: %s   (%.0f s)" % (n, "  ".join("%.3f" % v[0] if v else "  -  " for v in out["cases"][n]["class"]), time.time() - t0), flush=True)
    reps = [n for n in cases if n.startswith("world_seed")]
    table = {}
    for name, (l, n) in parts.items():
        rows_ = []
        for i in range(n):
            d = out["cases"]["data"][name][i]
            if d is None or any(out["cases"][q][name][i] is None for q in reps):
                rows_.append(None)
                continue
            v = np.array([out["cases"][q][name][i][0] for q in reps])
            sc = float(v.std(ddof=1))
            rows_.append({"data": d[0], "quoted_error": d[1], "no_noise": out["cases"]["world_no_noise"][name][i][0], "replica_mean": float(v.mean()), "scatter": sc,
                          "data_minus_mean_in_scatters": (d[0] - float(v.mean())) / sc, **info[name][i]})
        table[name] = rows_
    out["table"] = table
    names = {"class": ["mean muon pT %g to %g GeV" % (a, min(b, 68.0)) for a, b in ST.CLASSES], "configuration": CONF, "halves": HALVES}
    for name in parts:
        print("\n%s                                          rows    pairs    data +- quoted    no noise   replicas: mean, scatter    data - mean [scatters]" % name)
        for i, t in enumerate(table[name]):
            if t:
                print("  %-44s %5d %8.0f   %6.3f +- %.3f    %6.3f      %6.3f  %.3f            %+5.2f"
                      % (names[name][i], t["rows"], t["pairs"], t["data"], t["quoted_error"], t["no_noise"], t["replica_mean"], t["scatter"], t["data_minus_mean_in_scatters"]))
    if not SMOKE:
        T = table["configuration"]
        ia, ib = CONF.index("0.6-1.2 x 1.8-2.4, opposite sides"), CONF.index("1.2-1.8 x 1.2-1.8, opposite sides")
        big = [i for i, t in enumerate(T) if t and t["rows"] >= 100]
        ta, tb, t0c = T[ia], T[ib], table["class"][0]
        out["tests"] = {"KX1": bool(all(0.98 <= T[i]["no_noise"] <= 1.10 for i in big)),
                        "PX1": bool(ta["data"] < 0.75),
                        "PX2": bool(ta["data_minus_mean_in_scatters"] < -2.5 and ta["scatter"] < 1.5 * ta["quoted_error"]),
                        "PX3": bool(all(abs(T[i]["data_minus_mean_in_scatters"]) <= 2.5 for i in big if i != ia)),
                        "PX4": bool(abs((ta["data"] - ta["replica_mean"]) - (tb["data"] - tb["replica_mean"])) > 2.0 * math.hypot(ta["scatter"], tb["scatter"])),
                        "PX5": bool(t0c["data_minus_mean_in_scatters"] < -2.5)}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_where2%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def partitions():
    """The partitions of the Z offset groups used from "where3" on (the construction of "where2", unchanged):
    classes by mean muon pT, the twenty eta-configurations, the four halves of 0.6-1.2 x 1.8-2.4 opposite."""
    import ps_steps as ST
    cls_key, _ = ST.class_of_key()
    k = np.arange(NE * NE * NP)
    kp, kn = k // (NE * NP), (k // NP) % NE
    absb = lambda i: np.where(i < 4, 3 - i, i - 4)                      # 0: |eta| < 0.6 ... 3: 1.8 to 2.4
    ap, an, same = absb(kp), absb(kn), (kp < 4) == (kn < 4)
    lo_, hi_ = np.minimum(ap, an), np.maximum(ap, an)
    pair_index = {(a, b): i for i, (a, b) in enumerate((a, b) for a in range(4) for b in range(a, 4))}
    conf_key = np.array([pair_index[(int(a), int(b))] * 2 + (0 if sm else 1) for a, b, sm in zip(lo_, hi_, same)])
    rng_ = ("0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4")
    CONF = ["%s x %s, %s" % (rng_[a], rng_[b], sd) for (a, b) in pair_index for sd in ("same side", "opposite sides")]
    HALF = {(5, 0): 0, (0, 5): 1, (2, 7): 2, (7, 2): 3}                 # (eta bin of mu+, eta bin of mu-)
    half_key = np.array([HALF.get((int(a), int(b)), -1) for a, b in zip(kp, kn)])
    HALVES = ["mu+ at +0.6..+1.2, mu- at -2.4..-1.8", "mu+ at -2.4..-1.8, mu- at +0.6..+1.2", "mu+ at -1.2..-0.6, mu- at +1.8..+2.4", "mu+ at +1.8..+2.4, mu- at -1.2..-0.6"]
    return ST.CLASSES, cls_key, CONF, conf_key, HALVES, half_key


SUSPECT = ["0.6-1.2 x 1.8-2.4, opposite sides", "0-0.6 x 1.8-2.4, opposite sides"]
CONTROL = ["0.6-1.2 x 1.2-1.8, opposite sides", "1.2-1.8 x 1.2-1.8, opposite sides"]        # the same two mean pT (27 and 21 GeV), no outer end cap
NREP3 = 3 if SMOKE else 48


def stage_where3():
    """The amplitudes of "where2" against the RIGHT null, and the O part split by where its field sits.
    Added after reading "where2" (2026-12-03).  Its scatter came from a closed world whose truth is the kernel's
    simulated map.  That map is about twice the data's field in the end caps, and an amplitude's error goes like
    1 / (size of the pattern), so the world's scatter was about half the data's own error in the rows in question
    (0.6-1.2 x 1.8-2.4 opposite: 0.106 against a quoted 0.131; 0-0.6 x 1.8-2.4 opposite: 0.033 against 0.069) and
    "-5.3 scatters" overstated the second one.  Here the null is a world of the data's own size (a parametric
    bootstrap): truth = the fields fitted to ALL the data's rows at p = 1 (model with background, k = 1.5),
    pseudo-rows = the model's rows with those fields + noise of the data's size (seeds 20262100 + q for Z,
    20262200 + q for J/psi, q = 0..47).  In that world the linear law holds exactly.  Out-of-sample fields as in
    "where2" (J/psi rows and the Z groups with mean muon pT of at least 38.9 GeV).
    Second reading: the O part of each row is split into the part made by the field's cells with |eta| >= 1.8 and
    the rest, and one amplitude is fitted to each (E part kept at 1).
    Also written out: the first two phi-harmonics of the data's O per fine eta cell, and the per-row pieces of the
    data case (ps_where3_rows.npz) for the figure.
    Written before the run (probability):
      KY1       the data case reproduces "where2": every single-amplitude reading within 1e-6.
      KY2       the world without noise: every configuration with at least 100 rows reads between 0.97 and 1.12.
      PY1 (0.6) 0.6-1.2 x 1.8-2.4 opposite: the scatter is between 0.10 and 0.20 and the data's reading is more
                than 3 scatters below the replicas' mean.
      PY2 (0.5) 0-0.6 x 1.8-2.4 opposite: the scatter is between 0.05 and 0.09 and the data's reading is between
                1.5 and 3.5 scatters below the mean (not the 5.3 of "where2").
      PY3 (0.5) look-elsewhere: none of the 48 replicas has a configuration (at least 100 rows) as far from the
                others' mean, in scatters, as the data's farthest one.
      PY4 (0.6) the class below 26 GeV: the data's reading is more than 2.5 scatters below the mean.
      PY5 (0.5) the class 26 to 32.7 GeV: between 0.5 and 2.5 scatters below (alone, not significant).
      PY6 (0.6) replicas, configurations with at least 100 rows: the median of scatter / (mean quoted error) is
                between 0.9 and 1.3.
      PY7 (0.5) the split in 0.6-1.2 x 1.8-2.4 opposite: the amplitude of the outer cells' part is more than 2 of
                its scatters below the replicas' mean, and that of the rest is within 2 scatters.
    """
    import math
    t0 = time.time()
    fz, fj = shares()
    CL, cls_key, CONF, conf_key, HALVES, half_key = partitions()
    bz, bj = base_blocks()
    bz.dilute(fz)
    bj.dilute(fj)
    lab = lambda a: torch.as_tensor(a[bz.key], device=DEV)
    parts = {"class": (lab(cls_key), len(CL)), "configuration": (lab(conf_key), len(CONF)), "halves": (lab(half_key), 4)}
    (yz, wz), (yj, wj) = bz.data(), bj.data()
    train = (parts["class"][0] >= 3).to(F64)
    sz, sj = np.sqrt(bz.var_d + bz.var_m), np.sqrt(bj.var_d + bj.var_m)
    f0 = bz.rows(None)
    s0d = torch.as_tensor(bz.s0d, device=DEV)
    info = {name: [{"rows": int((l == i).sum()), "pairs": float(s0d[l == i].sum())} for i in range(n)] for name, (l, n) in parts.items()}
    ieta = torch.arange(NG, device=DEV) // NJ.NPg
    inner_O = torch.zeros(2 * NG, dtype=torch.bool, device=DEV)
    inner_O[NG:] = ~((ieta < 6) | (ieta >= NJ.NEg - 6))                 # the O cells with |eta| < 1.8

    xd, cd, pd_, H, _ = NJ.solve([bz, bj], [yz, yj], [wz, wj], ELL)
    del H
    tz, tj = bz.rows(xd).clone(), bj.rows(xd).clone()
    E_d, O_d = NJ.fields(xd)
    phi = -np.pi + (np.arange(NJ.NPg) + 0.5) * 2.0 * np.pi / NJ.NPg
    proj = lambda A, h, fn: (2.0 * np.mean(A * fn(h * phi)[None, :], axis=1)).tolist()
    harm = {"eta_lo": (-2.4 + 0.1 * np.arange(NJ.NEg)).tolist(), "O_mean": O_d.mean(axis=1).tolist(),
            "O_c1": proj(O_d, 1, np.cos), "O_s1": proj(O_d, 1, np.sin), "O_c2": proj(O_d, 2, np.cos), "O_s2": proj(O_d, 2, np.sin),
            "O_rms_centred": np.sqrt(np.mean((O_d - O_d.mean(axis=1, keepdims=True)) ** 2, axis=1)).tolist(),
            "E_rms_centred": np.sqrt(np.mean((E_d - E_d.mean(axis=1, keepdims=True)) ** 2, axis=1)).tolist()}

    def amplitudes(x, y, keep_rows=False):
        xe, xq = x.clone(), x.clone()
        xe[NG:] = 0.0
        xq[inner_O] = 0.0                                               # E and the O of the cells with |eta| >= 1.8
        f_full, f_e, f_q = bz.rows(x), bz.rows(xe), bz.rows(xq)
        r, ue, uo, u1 = bz.white(y - f0, wz), bz.white(f_e - f0, wz), bz.white(f_full - f_e, wz), bz.white(f_q - f_e, wz)
        u2 = uo - u1
        res = {}
        for name, (l, n) in parts.items():
            lst = []
            for i in range(n):
                s = l == i
                c = float(uo[s] @ uo[s]) if int(s.sum()) >= 20 else 0.0
                if c <= 0:
                    lst.append(None)
                    continue
                d = r[s] - ue[s]
                rec = {"a": float(uo[s] @ d) / c, "e": 1.0 / math.sqrt(c)}
                a11, a12, a22 = float(u1[s] @ u1[s]), float(u1[s] @ u2[s]), float(u2[s] @ u2[s])
                det = a11 * a22 - a12 * a12
                if a11 > 1e-3 * c and a22 > 1e-3 * c and det > 1e-6 * a11 * a22:        # both muons' cells make a real part of the pattern
                    g1, g2 = float(u1[s] @ d), float(u2[s] @ d)
                    rec.update({"a_out": (a22 * g1 - a12 * g2) / det, "e_out": math.sqrt(a22 / det), "a_in": (a11 * g2 - a12 * g1) / det, "e_in": math.sqrt(a11 / det),
                                "share_out": a11 / c})
                lst.append(rec)
            res[name] = lst
        if keep_rows:
            np.savez(os.path.join(HERE, "ps_where3_rows%s.npz" % TAG), r=r.cpu().numpy(), ue=ue.cpu().numpy(), uo=uo.cpu().numpy(), u_outer=u1.cpu().numpy(),
                     bins=np.asarray(bz.bins), key=np.asarray(bz.key), conf=conf_key[bz.key], cls=cls_key[bz.key], half=half_key[bz.key], pairs=np.asarray(bz.s0d),
                     w=wz.cpu().numpy())
        return res

    cases = {"data": (yz, yj), "world_no_noise": (tz, tj)}
    for q in range(NREP3):
        cases["world_seed_%d" % q] = (tz + torch.as_tensor(np.random.default_rng(20262100 + q).standard_normal(bz.nrow) * sz, device=DEV),
                                      tj + torch.as_tensor(np.random.default_rng(20262200 + q).standard_normal(bj.nrow) * sj, device=DEV))
    out = {"label": "probe, sandbox; data readings are not results", "ell": ELL, "classes": [list(c) for c in CL], "configurations": CONF, "halves": HALVES,
           "info": info, "replicas": NREP3, "data_in_sample_p1": {"chi2_Z": cd[0], "chi2_J": cd[1], "prior": pd_}, "harmonics_of_the_data_fields": harm, "cases": {}}
    for n, (y1, y2) in cases.items():
        xo, _, _, H, _ = NJ.solve([bz, bj], [y1, y2], [wz * train, wj], ELL)
        del H
        out["cases"][n] = amplitudes(xo, y1, keep_rows=(n == "data"))
        del xo
        if n in ("data", "world_no_noise") or n.endswith("_0") or n.endswith("7"):
            print("  %-14s class: %s   (%.0f s)" % (n, "  ".join("%.3f" % v["a"] if v else "  -  " for v in out["cases"][n]["class"]), time.time() - t0), flush=True)
    reps = [n for n in cases if n.startswith("world_seed")]
    names = {"class": ["mean muon pT %g to %g GeV" % (a, min(b, 68.0)) for a, b in CL], "configuration": CONF, "halves": HALVES}
    table = {}
    for name, (l, n) in parts.items():
        rows_ = []
        for i in range(n):
            d = out["cases"]["data"][name][i]
            if d is None or any(out["cases"][q][name][i] is None for q in reps):
                rows_.append(None)
                continue
            rec = {"name": names[name][i], **info[name][i]}
            for key, ek in (("a", "e"), ("a_out", "e_out"), ("a_in", "e_in")):
                if key not in d or any(key not in out["cases"][q][name][i] for q in reps):
                    continue
                v = np.array([out["cases"][q][name][i][key] for q in reps])
                qe = np.array([out["cases"][q][name][i][ek] for q in reps])
                sc = float(v.std(ddof=1))
                rec[key] = {"data": d[key], "quoted_error": d[ek], "no_noise": out["cases"]["world_no_noise"][name][i].get(key), "replica_mean": float(v.mean()), "scatter": sc,
                            "replica_mean_quoted_error": float(qe.mean()), "data_minus_mean_in_scatters": (d[key] - float(v.mean())) / sc}
            rows_.append(rec)
        table[name] = rows_
    out["table"] = table
    for name in parts:
        print("\n%-45s rows    pairs   data +- quoted   no noise  replicas: mean, scatter (quoted)  data - mean | outer cells: data, mean, scatter, dev | the rest: data, mean, scatter, dev" % name)
        for t in table[name]:
            if not t:
                continue
            a = t["a"]
            line = "  %-44s %5d %8.0f   %6.3f +- %.3f   %6.3f     %6.3f  %.3f (%.3f)       %+5.2f" % (t["name"], t["rows"], t["pairs"], a["data"], a["quoted_error"], a["no_noise"],
                                                                                                       a["replica_mean"], a["scatter"], a["replica_mean_quoted_error"], a["data_minus_mean_in_scatters"])
            for key in ("a_out", "a_in"):
                if key in t:
                    b = t[key]
                    line += "   | %6.3f %6.3f %.3f %+5.2f" % (b["data"], b["replica_mean"], b["scatter"], b["data_minus_mean_in_scatters"])
            print(line)
    T = table["configuration"]
    big = [i for i, t in enumerate(T) if t and t["rows"] >= (20 if SMOKE else 100)]
    V = np.array([[out["cases"][q]["configuration"][i]["a"] for i in big] for q in reps])          # replicas x configurations
    zd = np.array([T[i]["a"]["data_minus_mean_in_scatters"] for i in big])
    zr = np.zeros_like(V)
    for q in range(V.shape[0]):
        oth = np.delete(V, q, axis=0)
        zr[q] = (V[q] - oth.mean(axis=0)) / oth.std(axis=0, ddof=1)
    out["look_elsewhere"] = {"configurations": [CONF[i] for i in big], "data_z": zd.tolist(), "data_max_abs_z": float(np.abs(zd).max()), "data_chi2": float(np.sum(zd ** 2)),
                             "replica_max_abs_z": np.abs(zr).max(axis=1).tolist(), "replica_chi2": np.sum(zr ** 2, axis=1).tolist(),
                             "replicas_with_max_at_least_the_data": int(np.sum(np.abs(zr).max(axis=1) >= np.abs(zd).max())),
                             "replicas_with_chi2_at_least_the_data": int(np.sum(np.sum(zr ** 2, axis=1) >= np.sum(zd ** 2)))}
    L = out["look_elsewhere"]
    print("\nlook-elsewhere over %d configurations: the data's farthest is %.2f scatters, chi2 %.1f ; replicas: farthest %.2f on average (largest %.2f), chi2 %.1f on average ; "
          "replicas at least as far as the data: %d of %d (farthest), %d of %d (chi2)"
          % (len(big), L["data_max_abs_z"], L["data_chi2"], float(np.mean(L["replica_max_abs_z"])), float(np.max(L["replica_max_abs_z"])), float(np.mean(L["replica_chi2"])),
             L["replicas_with_max_at_least_the_data"], len(reps), L["replicas_with_chi2_at_least_the_data"], len(reps)))
    if not SMOKE:
        old = json.load(open(os.path.join(HERE, "ps_where2.json"), encoding="utf-8"))["cases"]["data"]
        ky1 = max(abs(v["a"] - o[0]) for name in parts for v, o in zip(out["cases"]["data"][name], old[name]) if v and o)
        ia, ib = CONF.index(SUSPECT[0]), CONF.index(SUSPECT[1])
        ta, tb, c0, c1 = T[ia], T[ib], table["class"][0], table["class"][1]
        ratio = float(np.median([T[i]["a"]["scatter"] / T[i]["a"]["replica_mean_quoted_error"] for i in big]))
        out["KY1_largest_difference"], out["scatter_over_quoted_median"] = ky1, ratio
        out["tests"] = {"KY1": bool(ky1 < 1e-6), "KY2": bool(all(0.97 <= T[i]["a"]["no_noise"] <= 1.12 for i in big)),
                        "PY1": bool(0.10 <= ta["a"]["scatter"] <= 0.20 and ta["a"]["data_minus_mean_in_scatters"] < -3.0),
                        "PY2": bool(0.05 <= tb["a"]["scatter"] <= 0.09 and -3.5 <= tb["a"]["data_minus_mean_in_scatters"] <= -1.5),
                        "PY3": bool(L["replicas_with_max_at_least_the_data"] == 0),
                        "PY4": bool(c0["a"]["data_minus_mean_in_scatters"] < -2.5), "PY5": bool(-2.5 <= c1["a"]["data_minus_mean_in_scatters"] <= -0.5),
                        "PY6": bool(0.9 <= ratio <= 1.3),
                        "PY7": bool("a_out" in ta and ta["a_out"]["data_minus_mean_in_scatters"] < -2.0 and abs(ta["a_in"]["data_minus_mean_in_scatters"]) < 2.0)}
        print("KY1 largest difference from where2: %.2e ; median of scatter / quoted error: %.3f" % (ky1, ratio))
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_where3%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def stage_leave():
    """Does the power go back to 1 when the rows in question are left out?  Added after "where2" (2026-12-03).
    The power profile of the data stage (model with background, k = 1.5) is repeated with rows left out (their
    weight set to zero):
        all          nothing left out                                   (the reading of the data stage)
        no_13o       without 0.6-1.2 x 1.8-2.4, opposite sides          (243 rows)
        no_13o_03o   also without 0-0.6 x 1.8-2.4, opposite sides       (491 rows)
        no_12o_22o   control: without 0.6-1.2 x 1.2-1.8 and 1.2-1.8 x 1.2-1.8, opposite sides (393 rows): the same
                     two mean pT (27 and 21 GeV), so the same loss of lever arm in pT, but no outer end cap
    The in-sample profile reads low (stage "world2"), and by how much may depend on the rows kept, so the offset is
    measured again in the world of the data's own fields (stage "where3"; truth p = 1), without noise and with
    three noise replicas (seeds 20262300 + q for Z, 20262310 + q for J/psi), for "all" and for "no_13o_03o".
    For nested sets of rows the change of the reading has the error sqrt(sigma_left_out^2 - sigma_all^2).
    Written before the run (probability):
      KL0       data, all: 1.154 (Z only) and 1.080 (joint) within 0.003 (ps_data_run.json, k = 1.5).
      KL1       world, all: the three replicas' mean is within 0.05 of "world2"'s 0.934 (Z only) and 0.901 (joint).
      PL1 (0.55) data, no_13o_03o, Z only: the reading is at least 0.10 below "all", and, shifted by the world's
                offset for the same rows, within 1.5 of its errors of 1.
      PL2 (0.6) data, the control, Z only: the reading moves by less than half of what no_13o_03o moves it, or rises.
      PL3 (0.5) data, no_13o_03o, Z only: the fall is more than 2 of sqrt(sigma_left_out^2 - sigma_all^2).
    """
    t0 = time.time()
    fz, fj = shares()
    CL, cls_key, CONF, conf_key, HALVES, half_key = partitions()
    bz, bj = base_blocks()
    bz.dilute(fz)
    bj.dilute(fj)
    (yz, wz), (yj, wj) = bz.data(), bj.data()
    conf_row = conf_key[bz.key]
    s0d = np.asarray(bz.s0d)

    def keep(names):
        return ~np.isin(conf_row, [CONF.index(n) for n in names])

    masks = {"all": np.ones(bz.nrow, bool), "no_13o": keep(SUSPECT[:1]), "no_13o_03o": keep(SUSPECT), "no_12o_22o": keep(CONTROL)}
    left = {n: {"rows_left_out": int((~m).sum()), "pairs_left_out": float(s0d[~m].sum())} for n, m in masks.items()}
    W = {n: wz * torch.as_tensor(m, dtype=F64, device=DEV) for n, m in masks.items()}
    xd, _, _, H, _ = NJ.solve([bz, bj], [yz, yj], [wz, wj], ELL)
    del H
    tz, tj = bz.rows(xd).clone(), bj.rows(xd).clone()
    sz, sj = np.sqrt(bz.var_d + bz.var_m), np.sqrt(bj.var_d + bj.var_m)
    nz, nj = bz.nrow, bj.nrow
    del bz, bj, xd
    torch.cuda.empty_cache()
    cases = {"data_" + n: dict(yz=yz, wz=W[n], fz=fz, yj=yj, wj=wj, fj=fj) for n in masks}
    worlds = {"world_no_noise": (tz, tj)}
    for q in range(1 if SMOKE else 3):
        worlds["world_seed_%d" % q] = (tz + torch.as_tensor(np.random.default_rng(20262300 + q).standard_normal(nz) * sz, device=DEV),
                                       tj + torch.as_tensor(np.random.default_rng(20262310 + q).standard_normal(nj) * sj, device=DEV))
    for tag, (y1, y2) in worlds.items():
        for n in ("all", "no_13o_03o"):
            cases["%s_%s" % (tag, n)] = dict(yz=y1, wz=W[n], fz=fz, yj=y2, wj=wj, fj=fj)
    out = {"label": "probe, sandbox; data readings are not results", "ell": ELL, "left_out": left, "suspect": SUSPECT, "control": CONTROL,
           "power": profile("power", POWERS, cases, t0)}
    if len(POWERS) >= 3:
        P = out["power"]
        out["summary"] = {}
        for key in ("Z_only", "joint"):
            S = {"world": {}, "data": {}}
            for n in ("all", "no_13o_03o"):
                v = np.array([P["%s_%s" % (tag, n)][key]["at"] for tag in worlds if tag != "world_no_noise"])
                S["world"][n] = {"replicas": v.tolist(), "mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None,
                                 "no_noise": P["world_no_noise_" + n][key]["at"]}
            a0, s0 = P["data_all"][key]["at"], P["data_all"][key]["sigma"]
            for n in masks:
                q = P["data_" + n][key]
                rec = {"at": q["at"], "sigma": q["sigma"], "minus_all": q["at"] - a0}
                if n != "all" and q["sigma"] and q["sigma"] > s0:
                    rec["error_of_the_change"] = float(np.sqrt(q["sigma"] ** 2 - s0 ** 2))
                    rec["change_in_errors"] = rec["minus_all"] / rec["error_of_the_change"]
                wn = "all" if n == "all" else "no_13o_03o"                      # the offset measured with as many low-pT rows left out
                off = S["world"][wn]
                err = float(np.hypot(q["sigma"], off["se"] or 0.0)) if q["sigma"] else None
                rec["shifted"], rec["shifted_error"] = q["at"] + 1.0 - off["mean"], err
                rec["from_1_in_errors"] = (rec["shifted"] - 1.0) / err if err else None
                S["data"][n] = rec
                print("  %-6s data, %-11s: %.3f +- %s ; minus all %+.3f%s ; shifted by the world's offset (%.3f): %.3f, %s errors from 1"
                      % (key, n, q["at"], "%.3f" % q["sigma"] if q["sigma"] else "undefined", rec["minus_all"],
                         " (%+.2f errors of the change)" % rec["change_in_errors"] if "change_in_errors" in rec else "", off["mean"], rec["shifted"],
                         "%+.2f" % rec["from_1_in_errors"] if rec["from_1_in_errors"] is not None else "undefined"))
            for n in ("all", "no_13o_03o"):
                w_ = S["world"][n]
                print("  %-6s world, %-10s: replicas %s ; mean %.3f ; no noise %.3f" % (key, n, "  ".join("%.3f" % x for x in w_["replicas"]), w_["mean"], w_["no_noise"]))
            out["summary"][key] = S
        Z = out["summary"]["Z_only"]
        d_s, d_c = Z["data"]["no_13o_03o"], Z["data"]["no_12o_22o"]
        out["tests"] = {"KL0": bool(abs(Z["data"]["all"]["at"] - 1.154) < 0.003 and abs(out["summary"]["joint"]["data"]["all"]["at"] - 1.080) < 0.003),
                        "KL1": bool(abs(Z["world"]["all"]["mean"] - 0.934) < 0.05 and abs(out["summary"]["joint"]["world"]["all"]["mean"] - 0.901) < 0.05),
                        "PL1": bool(d_s["minus_all"] <= -0.10 and d_s["from_1_in_errors"] is not None and abs(d_s["from_1_in_errors"]) < 1.5),
                        "PL2": bool(d_c["minus_all"] > 0 or abs(d_c["minus_all"]) < 0.5 * abs(d_s["minus_all"])),
                        "PL3": bool(d_s.get("change_in_errors") is not None and d_s["change_in_errors"] < -2.0)}
        print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_leave%s.json" % TAG), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    {"share": stage_share, "world": stage_world, "data": stage_data, "world2": stage_world2, "split": stage_split, "where": stage_where,
     "where2": stage_where2, "where3": stage_where3, "leave": stage_leave}[STAGE]()
