# -*- coding: utf-8 -*-
"""Z-prime extrapolation of the trained dimuon response: PROBE, SANDBOX (2026-12-03).  Nothing here is a result and the
extrapolation is NOT validated.  No arguments (env vars only: ZP_N_Z_FILES, default 1).

Truth: Z' -> mu mu, PYTHIA 8.318, 8 TeV, SSM, only the Z' contribution (Zprime:gmZmode = 3), no MPI / hadronisation,
QED FSR on, M = 500 / 1000 / 2000 GeV (mHat in 0.8-1.2 M), 200,000 events each, seeds 76100001 / 76200001 / 76300001
(zp_pythia.cc, gen_zprime.sh), row format of ZTG1-r (22 float32).  Z reference: the first ZTG1-r part file (D:/otus_program_data/ZTG1-r).
m_true = the pair mass AFTER radiation (column 0: what the detector response acts on); the half-width against the
boson mass (column 11) is also stored.  Unit weights.

Variants (kernel driven as in g3fit3_gpu.make_model / chunk_entries / nc_extract; no pair-cell selection, only the
kernel's own validity: both muons good, corrected pT > 3.5 GeV, |eta_reco| < 2.4):
  V0  kernel as is (its phi map ON), no correction layer
  V1  kernel as is + layer at kbase3 theta (all 12 numbers)
  V2  kernel phi map OFF, layer at kbase3 with c, s = 0, + per-muon fields  r' += E[cell] + q (pT/45) O[cell]
      (E, O of nc_gn_honest_data.npz on the 48 x 96 grid of the GENERATOR eta, phi in the kernel's rotated frame)
Uncertainties (first order, probe): V1: kbase3 covariance of (a, kappa) x 2 groups propagated by central differences with
a 1-sigma step (the full 12 x 12 block is stored beside it); V2: the same for (a, kappa) plus 40 draws of independent
8 x 12 bin errors sd_bin_O on O (the bin correlations rho_bin_O are ignored) and a coherent +-1 sd_bin_O shift.

Known answers (written before the run):
 KZ1  the generated Z' line shape (mode of m_boson) is within 0.5 % of M and every stored event has two opposite-sign muons.
 KZ2  the same code path on the Z sample at V0 gives a 68 % half-width of m_reco/m_true - 1 between 1 % and 2.5 %.
 KZ3  V2 with E = O = 0 and V1 with c = s = 0 and the kernel map off give identical masses (1e-9 relative).
Predictions (2026-12-03, probability):
 Q1 (0.6) at M = 1000 more than 90 % of the Z' muons lie above the highest pT the kernel was trained on
          (declared 200 GeV; the empirical maximum of the training sample is also reported).
 Q2 (0.6) at M = 1000 with both muons at |eta| < 1.2 the O field modulates the mean mass shift by 1.5 % to 3 % rms over phi (V2).
 Q3 (0.5) the V0 68 % half-width at 1000 GeV is NOT between 4 % and 8 %.
Output: zp_response.json, zp_response_arrays.npz (per-event arrays for the figure).
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROBES = os.path.join(ROOT, "probes")
os.environ.setdefault("G3FIT3_GPU_PIECE", "600000")
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_phi_binning"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_tables_at_solution"))
sys.stdout.reconfigure(encoding="utf-8")
import fine_engine as FE  # noqa: E402
import torch  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402

DATA_ZP = "D:/otus_program_data/ZP_probe"
DATA_Z = "D:/otus_program_data/ZTG1-r"
MASSES = (500, 1000, 2000)
SEED = [20261203]
M_MU = 0.1056583745
PT_REF = 45.0
RNG = np.random.default_rng(20261204)
NPHI_PLOT = 12


def wait_gpu():
    for _ in range(30):
        used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
        if used <= 6500:
            return used
        print("GPU busy (%d MiB), waiting 60 s" % used, flush=True)
        time.sleep(60)
    raise RuntimeError("GPU stayed busy")


def read_bin(path):
    return np.fromfile(path, dtype=np.float32).reshape(-1, 22)


def pool_of(a):
    """Pool layout of the engine: all first muons, then all second muons."""
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    return {"n": int(a.shape[0]), "q": cat(6, 10).astype(np.int8), "pt": cat(3, 7).astype(np.float32),
            "gpt": cat(3, 7).astype(np.float64), "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}


class Layer:
    """The correction layer and the fields, on the chunk tensors."""

    def __init__(self, theta, E=None, O=None):
        self.par = GG.G.par4(np.asarray(theta, float))
        self.E, self.O = E, O

    def rp(self, ch, c_s_off=False, fields=True):
        g = GG.group4(ch["eta"])
        dev = GG.S["dev"]
        pick = lambda name: GG.t(np.concatenate([np.asarray(self.par[name], dtype=np.float64), [0.0]]))[g]
        ptd, ph = ch["pt"].to(torch.float64), ch["phi"].to(torch.float64)
        x = ch["q"].to(torch.float64) * ptd / PT_REF
        cc, ss = (torch.zeros_like(ptd), torch.zeros_like(ptd)) if c_s_off else (pick("c"), pick("s"))
        shift = x * (cc * torch.cos(ph) + ss * torch.sin(ph) + pick("d")) + pick("a") - pick("eps") / ptd
        if fields and self.E is not None:
            eg, pg = ch["eta"].to(torch.float64), ph
            row = torch.clamp(((eg + 2.4) * 10.0).to(torch.int64), 0, 47)
            col = torch.clamp(((pg + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95)
            ok = eg.abs() < 2.4
            Ef = torch.where(ok, self.E[row, col], torch.zeros_like(eg))
            Of = torch.where(ok, self.O[row, col], torch.zeros_like(eg))
            shift = shift + Ef + x * Of
        return torch.where(g < 4, ch["center"] + (1.0 + pick("kappa")) * (ch["r"] - ch["center"]) + shift, ch["r"])


def mass_of(ch, rp):
    """chunk_entries' pT -> mass without the pair-cell selection; returns mass and a validity mask."""
    n = ch["n"]
    r = ch["r"]
    good = (r > -1.5) & (rp > -1.0)
    pt = ch["gpt"] / (1.0 + torch.where(good, rp, torch.zeros_like(rp)))
    p1, p2 = pt[:n], pt[n:]
    ae = ch["eta_r"].abs()
    valid = good[:n] & good[n:] & (p1 > GG.S["pt_min"]) & (p2 > GG.S["pt_min"]) & (ae[:n] < GG.S["eta_max"]) & (ae[n:] < GG.S["eta_max"])
    c1, sh = torch.cosh(ch["eta_r"]), torch.sinh(ch["eta_r"])
    mm = M_MU * M_MU
    e1 = torch.sqrt(p1 * p1 * c1[:n] ** 2 + mm)
    e2 = torch.sqrt(p2 * p2 * c1[n:] ** 2 + mm)
    m = torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (ch["cdphi"] + sh[:n] * sh[n:])), min=0.0))
    return m, valid


def run_pass(pool, map_off, fns):
    """One kernel pass (same random draws for the same seed).  fns: {name: callable(ch) -> (m, valid) tensors}.
    Returns {name: (m, valid)} numpy plus event info (generator phi of the positive muon, gen/reco |eta|, muon pT)."""
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    if map_off:
        kern.cmap.zero_()
    try:
        P = GG.pool_to_device(pool)
        m = GG.make_model("Z", P, np.arange(pool["n"], dtype=np.int64), SEED, n_rep=1, weights=None)
        res = {k: ([], []) for k in fns}
        info = {k: [] for k in ("phi_pos", "ae1", "ae2", "pt1", "pt2")}
        with torch.no_grad():
            for ch in m["chunks"]:
                n = ch["n"]
                for k, f in fns.items():
                    mm, v = f(ch)
                    res[k][0].append(mm.cpu().numpy())
                    res[k][1].append(v.cpu().numpy())
                phi = ch["phi"].to(torch.float64)
                info["phi_pos"].append(torch.where(ch["pos1"], phi[:n], phi[n:]).cpu().numpy())
                ae = ch["eta_r"].abs()
                info["ae1"].append(ae[:n].cpu().numpy())
                info["ae2"].append(ae[n:].cpu().numpy())
                info["pt1"].append(ch["gpt"][:n].cpu().numpy())
                info["pt2"].append(ch["gpt"][n:].cpu().numpy())
        GG.free(m)
        del P
        torch.cuda.empty_cache()
    finally:
        kern.cmap.copy_(saved)
    out = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in res.items()}
    return out, {k: np.concatenate(v) for k, v in info.items()}


# ----------------------------------------------------------------------------------------------- statistics
def q16_84(x):
    lo, med, hi = np.percentile(x, [15.865, 50.0, 84.135])
    return float(med), float(0.5 * (hi - lo))


def stat(x, sel=None):
    if sel is not None:
        x = x[sel]
    if x.size < 50:
        return {"n": int(x.size), "median": None, "half68": None}
    med, hw = q16_84(x)
    return {"n": int(x.size), "median": med, "half68": hw}


def phi_modulation(x, phi, sel=None):
    if sel is not None:
        x, phi = x[sel], phi[sel]
    b = np.clip(((phi + np.pi) / (2 * np.pi) * NPHI_PLOT).astype(int), 0, NPHI_PLOT - 1)
    mean = np.array([x[b == i].mean() for i in range(NPHI_PLOT)])
    se = np.array([x[b == i].std() / np.sqrt((b == i).sum()) for i in range(NPHI_PLOT)])
    d = mean - mean.mean()
    rms = float(np.sqrt(np.mean(d ** 2)))
    noise = float(np.sqrt(np.mean(se ** 2)))
    return {"rms": rms, "ptp": float(mean.max() - mean.min()), "noise_rms": noise,
            "rms_noise_subtracted": float(np.sqrt(max(rms ** 2 - noise ** 2, 0.0))), "mean_per_bin": mean.tolist(), "n": int(x.size)}


def readings(x, info, mtrue_pair=None):
    """x = m_reco/m_true - 1 of the valid events and their info."""
    both_lo = (info["ae1"] < 1.2) & (info["ae2"] < 1.2)
    both_hi = (info["ae1"] >= 1.2) & (info["ae2"] >= 1.2)
    return {"all": stat(x), "both_abs_eta_below_1.2": stat(x, both_lo), "both_abs_eta_above_1.2": stat(x, both_hi),
            "mixed": stat(x, ~both_lo & ~both_hi),
            "phi_all": phi_modulation(x, info["phi_pos"]), "phi_both_below_1.2": phi_modulation(x, info["phi_pos"], both_lo)}


def main():
    t0 = time.time()
    print("GPU used at start: %d MiB" % wait_gpu(), flush=True)
    FE.layout("Z")
    kb = json.load(open(os.path.join(PROBES, "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    names, theta = kb["names"], np.array(kb["theta"], float)
    cov = np.array(kb["cov"], float)[:12, :12]
    sig_chk = float(np.max(np.abs(np.sqrt(np.diag(cov)) / np.array(kb["sigma"][:12], float) - 1.0)))
    z = np.load(os.path.join(PROBES, "2026-12-03_network_chain", "nc_gn_honest_data.npz"))
    dev = GG.S["dev"]
    E_np, O_np, sdO = z["E"].astype(float), z["O"].astype(float), z["sd_bin_O"].astype(float)
    Et, Ot = torch.as_tensor(E_np, device=dev), torch.as_tensor(O_np, device=dev)
    theta_cs0 = theta.copy()
    theta_cs0[[2, 3, 8, 9]] = 0.0
    L1 = Layer(theta)                        # V1
    L2 = Layer(theta_cs0, Et, Ot)            # V2
    L2zero = Layer(theta_cs0, torch.zeros_like(Et), torch.zeros_like(Ot))
    ak = [0, 1, 6, 7]                        # a, kappa of both groups
    idx2 = [i for i in range(12) if i not in (2, 3, 8, 9)]
    cov_ak = cov[np.ix_(ak, ak)]
    steps = np.sqrt(np.diag(cov))

    def layer_fn(theta_v, with_fields, c_s_off, Efield=None, Ofield=None):
        L = Layer(theta_v, Efield if with_fields else None, Ofield if with_fields else None)
        return lambda ch: mass_of(ch, L.rp(ch, c_s_off=c_s_off, fields=with_fields))

    samples = {}
    for M in MASSES:
        f = glob.glob(os.path.join(DATA_ZP, "zp_%d_*.bin" % M))[0]
        samples[M] = read_bin(f)
    zf = sorted(glob.glob(os.path.join(DATA_Z, "part_*.bin")))[:int(os.environ.get("ZP_N_Z_FILES", "1"))]
    samples[91] = np.concatenate([read_bin(p) for p in zf])
    train = json.load(open(os.path.join(HERE, "zp_ranges_and_data.json")))
    thr = train["thresholds_for_outside"]

    out = {"label": "probe, sandbox: numbers are not results; the extrapolation is not validated", "seed": SEED, "pythia": "8.318",
           "kbase3_sigma_check_max_rel": sig_chk, "masses": {}}
    arrays = {}
    kz1 = {}
    for M in (91,) + MASSES:
        a = samples[M]
        mt = a[:, 0].astype(np.float64)
        mb = a[:, 11].astype(np.float64)
        pool = pool_of(a)
        rec = {"n_events": int(a.shape[0])}
        # ---- KZ1 (Z' only) and truth-side facts
        if M != 91:
            h, ed = np.histogram(mb, bins=np.arange(0.8 * M, 1.2 * M + 1e-9, 0.0025 * M))
            mode = 0.5 * (ed[np.argmax(h)] + ed[np.argmax(h) + 1])
            qs = a[:, 6] * a[:, 10]
            rec["KZ1"] = {"mode_m_boson": float(mode), "mode_over_M_minus_1": float(mode / M - 1), "all_opposite_sign": bool(np.all(qs == -1)),
                          "all_charges_pm1": bool(np.all(np.abs(a[:, 6]) == 1) and np.all(np.abs(a[:, 10]) == 1)),
                          "median_m_pair": float(np.median(mt)), "median_m_boson": float(np.median(mb))}
        pts = np.concatenate([a[:, 3], a[:, 7]])
        rec["muon_pt"] = {"median": float(np.median(pts)), "q16": float(np.percentile(pts, 16)), "q84": float(np.percentile(pts, 84)),
                          "outside_training_range": {k: float((pts > v).mean()) for k, v in thr.items()}}
        # ---- pass A: kernel map on  (V0, V1 and the derivative evaluations of V1)
        fnsA = {"V0": lambda ch: mass_of(ch, ch["r"]), "V1": layer_fn(theta, False, False)}
        fnsA["V1"] = (lambda L: (lambda ch: mass_of(ch, L.rp(ch))))(L1)
        for i in range(12):
            for sgn, tag in ((1, "p"), (-1, "m")):
                th = theta.copy()
                th[i] += sgn * steps[i]
                fnsA["V1_%d%s" % (i, tag)] = (lambda L: (lambda ch: mass_of(ch, L.rp(ch))))(Layer(th))
        resA, infoA = run_pass(pool, False, fnsA)
        # ---- pass B: kernel map off  (V2, derivative evaluations, O draws, KZ3 pieces)
        fnsB = {"V2": (lambda L: (lambda ch: mass_of(ch, L.rp(ch))))(L2),
                "V2zero": (lambda L: (lambda ch: mass_of(ch, L.rp(ch))))(L2zero),
                "V1_cs0_mapoff": (lambda L: (lambda ch: mass_of(ch, L.rp(ch, c_s_off=True, fields=False))))(Layer(theta))}
        for i in idx2:
            for sgn, tag in ((1, "p"), (-1, "m")):
                th = theta_cs0.copy()
                th[i] += sgn * steps[i]
                fnsB["V2_%d%s" % (i, tag)] = (lambda L: (lambda ch: mass_of(ch, L.rp(ch))))(Layer(th, Et, Ot))
        for sgn, tag in ((1, "p"), (-1, "m")):
            Oc = Ot + sgn * torch.as_tensor(np.kron(sdO, np.ones((6, 8))), device=dev)
            fnsB["V2_Ocoh_" + tag] = (lambda L: (lambda ch: mass_of(ch, L.rp(ch))))(Layer(theta_cs0, Et, Oc))
        ND = 40
        for k in range(ND):
            Od = Ot + torch.as_tensor(np.kron(RNG.standard_normal(sdO.shape) * sdO, np.ones((6, 8))), device=dev)
            fnsB["V2_Odraw_%d" % k] = (lambda L: (lambda ch: mass_of(ch, L.rp(ch))))(Layer(theta_cs0, Et, Od))
        resB, infoB = run_pass(pool, True, fnsB)
        # ---- KZ3
        mz, vz = resB["V2zero"]
        m1, v1 = resB["V1_cs0_mapoff"]
        rec["KZ3"] = {"max_rel_mass_diff": float(np.max(np.abs(mz - m1) / np.maximum(m1, 1e-12))), "valid_equal": bool(np.array_equal(vz, v1))}
        # ---- readings
        def resp(res, key, ref=mt):
            m, v = res[key]
            return m, v

        def xval(res, key, ref=mt):
            m, v = res[key]
            return (m[v] / ref[v] - 1.0), v

        rec["variants"] = {}
        for var, res, info in (("V0", resA, infoA), ("V1", resA, infoA), ("V2", resB, infoB)):
            x, v = xval(res, var)
            inf = {k: val[v] for k, val in info.items()}
            r = readings(x, inf)
            r["valid_fraction"] = float(v.mean())
            xb, _ = xval(res, var, mb)
            r["half68_vs_m_boson"] = stat(xb)["half68"]
            r["median_vs_m_boson"] = stat(xb)["median"]
            rec["variants"][var] = r
            arrays["%d_%s_x" % (M, var)] = x.astype(np.float32)
            arrays["%d_%s_phi" % (M, var)] = inf["phi_pos"].astype(np.float32)
            arrays["%d_%s_both_lo" % (M, var)] = ((inf["ae1"] < 1.2) & (inf["ae2"] < 1.2))
        # ---- uncertainties (statistic = median, half68 of "all"; also the phi rms of V2 for the O draws)
        def f2(res, key):
            m, v = res[key]
            x = m[v] / mt[v] - 1.0
            med, hw = q16_84(x)
            return np.array([med, hw])

        def jac(res, base, idxs):
            J = np.zeros((len(idxs), 2))
            for n_, i in enumerate(idxs):
                J[n_] = (f2(res, "%s_%dp" % (base, i)) - f2(res, "%s_%dm" % (base, i))) / (2.0 * steps[i])
            return J
        unc = {}
        for var, res in (("V1", resA), ("V2", resB)):
            J = jac(res, var, ak)
            C = cov_ak
            var_ak = np.einsum("ik,ij,jl->kl", J, C, J)
            idxs = list(range(12)) if var == "V1" else idx2
            Jf = jac(res, var, idxs)
            vf = np.einsum("ik,ij,jl->kl", Jf, cov[np.ix_(idxs, idxs)], Jf)
            unc[var] = {"params_all_sigma_median": float(np.sqrt(vf[0, 0])), "params_all_sigma_half68": float(np.sqrt(vf[1, 1])),
                        "params_ak_sigma_median": float(np.sqrt(var_ak[0, 0])), "params_ak_sigma_half68": float(np.sqrt(var_ak[1, 1])),
                        "jacobian_median_half68_per_param": {names[i]: J[n_].tolist() for n_, i in enumerate(ak)}}
        # O draws
        draws = np.array([f2(resB, "V2_Odraw_%d" % k) for k in range(ND)])
        rms_draw = []
        for k in range(ND):
            m, v = resB["V2_Odraw_%d" % k]
            x = m[v] / mt[v] - 1.0
            sel = ((infoB["ae1"][v] < 1.2) & (infoB["ae2"][v] < 1.2))
            rms_draw.append(phi_modulation(x, infoB["phi_pos"][v], sel)["rms"])
        base2 = f2(resB, "V2")
        coh = {t: (f2(resB, "V2_Ocoh_" + t) - base2).tolist() for t in ("p", "m")}
        unc["V2"].update({"O_draws_sd_median": float(draws[:, 0].std()), "O_draws_sd_half68": float(draws[:, 1].std()),
                          "O_draws_phi_rms_both_below_1.2": [float(np.mean(rms_draw)), float(np.std(rms_draw))],
                          "O_coherent_shift_median_half68": coh})
        for var in ("V1", "V2"):
            s_m = unc[var]["params_ak_sigma_median"]
            s_h = unc[var]["params_ak_sigma_half68"]
            if var == "V2":
                s_m = float(np.hypot(s_m, unc[var]["O_draws_sd_median"]))
                s_h = float(np.hypot(s_h, unc[var]["O_draws_sd_half68"]))
            unc[var]["band_sigma_median"], unc[var]["band_sigma_half68"] = s_m, s_h
        # the V0 half-width has no layer uncertainty
        rec["uncertainty"] = unc
        out["masses"][str(M)] = rec
        v1_ = rec["variants"]
        print("M=%4d: half68 V0 %.4f V1 %.4f V2 %.4f | median V0 %+.4f V1 %+.4f V2 %+.4f | outside200 %.3f | %.0f s" % (
            M, v1_["V0"]["all"]["half68"], v1_["V1"]["all"]["half68"], v1_["V2"]["all"]["half68"],
            v1_["V0"]["all"]["median"], v1_["V1"]["all"]["median"], v1_["V2"]["all"]["median"],
            rec["muon_pt"]["outside_training_range"]["declared_200"], time.time() - t0), flush=True)
    # ---- known answers and predictions
    kz2 = out["masses"]["91"]["variants"]["V0"]["all"]["half68"]
    m1000 = out["masses"]["1000"]
    out["known_answers"] = {
        "KZ1": {str(M): {"mode_over_M_minus_1": out["masses"][str(M)]["KZ1"]["mode_over_M_minus_1"],
                         "met": bool(abs(out["masses"][str(M)]["KZ1"]["mode_over_M_minus_1"]) < 0.005 and out["masses"][str(M)]["KZ1"]["all_opposite_sign"]
                                     and out["masses"][str(M)]["KZ1"]["all_charges_pm1"])} for M in MASSES},
        "KZ2": {"half68_V0_Z": kz2, "met": bool(0.01 <= kz2 <= 0.025)},
        "KZ3": {str(M): {"max_rel": out["masses"][str(M)]["KZ3"]["max_rel_mass_diff"],
                         "met": bool(out["masses"][str(M)]["KZ3"]["max_rel_mass_diff"] < 1e-9)} for M in (91,) + MASSES}}
    q2 = m1000["variants"]["V2"]["phi_both_below_1.2"]
    out["predictions"] = {
        "Q1": {"outside_declared_200": m1000["muon_pt"]["outside_training_range"]["declared_200"],
               "outside_empirical_max": m1000["muon_pt"]["outside_training_range"]["empirical_max"],
               "met": bool(m1000["muon_pt"]["outside_training_range"]["declared_200"] > 0.9)},
        "Q2": {"phi_rms": q2["rms"], "phi_rms_noise_subtracted": q2["rms_noise_subtracted"], "noise_rms": q2["noise_rms"], "ptp": q2["ptp"],
               "met": bool(0.015 <= q2["rms_noise_subtracted"] <= 0.03)},
        "Q3": {"half68_V0_1000": m1000["variants"]["V0"]["all"]["half68"], "met": bool(not (0.04 <= m1000["variants"]["V0"]["all"]["half68"] <= 0.08))}}
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "zp_response.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(HERE, "zp_response_arrays.npz"), **{k: v for k, v in arrays.items() if k.endswith(("V1_x", "V1_phi", "V2_x", "V2_phi", "V1_both_lo", "V2_both_lo")) and k.startswith(("1000_",))})
    print(json.dumps(out["known_answers"], indent=1))
    print(json.dumps(out["predictions"], indent=1))


if __name__ == "__main__":
    main()
