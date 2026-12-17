# -*- coding: utf-8 -*-
"""How many combinations of the coefficients of a "network version" of the correction layer are fixed by the
data: a probe for planning (Ziqing, 2026-11-27).  Nothing here is a result.

The correction layer has six constants per |eta| group.  Here every constant becomes a function, written on a
basis (each of the four |eta| groups of fsh2 cut in two: eight |eta| bins; even and odd in eta; harmonics
0..4 in phi; three functions of pT for the resolution):
  a-type      r -> r + phi_k B_k(eta, phi)                              (scale)
  d-type      r -> r + phi_k B_k(eta, phi) q pT / PT_REF                (charge-dependent shift; the layer's c, s, d)
  kappa-type  r -> r + phi_k B_k(eta, pT) (r - centre)                  (resolution)
  eps-type    r -> r - phi_k B_k(eta) / pT                              (energy loss)
The twelve parameters of the layer are sums of basis functions, which gives a known-answer check: the
derivative of the statistics along those sums must equal the library's own J.

For the statistics, bins and covariance C of the configuration of the data sample size (config_D of a sandbox
run-through), with the derivative J_b of the statistics with respect to the coefficients (central differences,
the library's steps), the information matrix J_b^T C^-1 J_b is written in units of the prior widths and its
eigenvalues lambda are counted: lambda >= 9 fixed by the data (the data alone give an error of at most one
third of the prior), lambda <= 1/9 back to the prior, in between partial.  This is the rule of section 5
(rho = 1 / sqrt(1 + lambda): 0.316 and 0.949) applied to combinations instead of single parameters.

The priors of the new coefficients are a proposal of this probe (the layer's prior of the same kind and group;
phi harmonics of the d-type take the prior of c and s), so the counts are also given with all priors scaled by
1/3 and by 3.  The noise of J_b is checked with a second, independent reference model (the cross product
J_1^T C^-1 J_2 has no noise bias).

usage: python -B spectrum.py <folder of a sandbox run-through with parts/ (level 2 or 3)> [sandbox level, default 2]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.abspath(sys.argv[1])
os.environ["G3F_SANDBOX"] = sys.argv[2] if len(sys.argv) > 2 else "2"
sys.path.insert(0, RUN)
sys.stdout.reconfigure(encoding="utf-8")

import g3  # noqa: E402
import torch  # noqa: E402
from scipy import linalg as sla  # noqa: E402

C, G, G3, GG = g3.C, g3.G, g3.G3, g3.GG
PARS = list(g3.PARS)
M_MAX = 4
SCALES = (1.0 / 3.0, 1.0, 3.0)


def q(v, digits=3):
    return float("{:.{}e}".format(float(v), digits))


def build_basis(f, prior):
    """List of coefficients: kind, label, |eta| bin, functions of eta, phi, pT, prior width, step kind."""
    e4 = np.asarray(f.EDGES4, dtype=np.float64)
    edges = np.concatenate([[e4[0]], np.ravel([[0.5 * (lo + hi), hi] for lo, hi in zip(e4[:-1], e4[1:])])])   # eight bins
    pr = {p: float(s) for p, s in zip(PARS, prior)}
    out = []

    def eta_fn(i, odd):
        lo, hi = float(edges[i]), float(edges[i + 1])
        return lambda eta: ((eta.abs() >= lo) & (eta.abs() < hi)).to(torch.float64) * (torch.sign(eta) if odd else 1.0)

    def phi_fn(m, sine):
        if m == 0:
            return lambda ph: torch.ones_like(ph)
        return (lambda ph: torch.sin(m * ph)) if sine else (lambda ph: torch.cos(m * ph))

    def pt_fn(j):
        if j == 0:
            return lambda pt: torch.ones_like(pt)
        return lambda pt: torch.clamp(torch.log(pt / f.PT_REF) / 2.0, -1.5, 1.5) ** j

    harmonics = [(0, False)] + [(m, s) for m in range(1, M_MAX + 1) for s in (False, True)]
    for i in range(8):
        grp = "g{}".format(i // 4)
        for odd in (False, True):
            for m, sine in harmonics:
                tag = "eta{}{}_{}{}".format(i, "odd" if odd else "", "sin" if sine else "cos", m)
                out.append({"kind": "a", "label": "a_" + tag, "bin": i, "odd": odd, "m": m, "sine": sine, "eta": eta_fn(i, odd),
                            "phi": phi_fn(m, sine), "pt": pt_fn(0), "prior": pr["a_" + grp], "step": "a"})
                out.append({"kind": "d", "label": "d_" + tag, "bin": i, "odd": odd, "m": m, "sine": sine, "eta": eta_fn(i, odd),
                            "phi": phi_fn(m, sine), "pt": pt_fn(0), "prior": pr[("d_" if m == 0 else "c_") + grp], "step": "d"})
        for j in range(3):
            out.append({"kind": "kappa", "label": "kappa_eta{}_pt{}".format(i, j), "bin": i, "odd": False, "m": 0, "sine": False, "j": j,
                        "eta": eta_fn(i, False), "phi": phi_fn(0, False), "pt": pt_fn(j), "prior": pr["kappa_" + grp], "step": "kappa"})
        out.append({"kind": "eps", "label": "eps_eta{}".format(i), "bin": i, "odd": False, "m": 0, "sine": False,
                    "eta": eta_fn(i, False), "phi": phi_fn(0, False), "pt": pt_fn(0), "prior": pr["eps_" + grp], "step": "eps"})
    return out, edges


def form_of(b, coef, pt_ref):
    def form(ch):
        r, c = ch["r"], ch["center"]
        act = (r > -1.5) & (GG.group4(ch["eta"]) < 4)
        eta, ph, ptd = ch["eta"].to(torch.float64), ch["phi"].to(torch.float64), ch["pt"].to(torch.float64)
        B = b["eta"](eta) * b["phi"](ph) * b["pt"](ptd)
        if b["kind"] == "a":
            new = r + coef * B
        elif b["kind"] == "d":
            new = r + coef * B * ch["q"].to(torch.float64) * ptd / pt_ref
        elif b["kind"] == "kappa":
            new = r + coef * B * (r - c)
        else:
            new = r - coef * B / ptd
        return torch.where(act, new, r)
    return form


def jac_basis(models, basis, cfg, f):
    """(statistics, coefficients): central differences with the library's step of the kind, per resonance."""
    used, which, zero = cfg["used"], cfg["which"], np.zeros(12)
    cols = []
    for b in basis:
        d = {}
        for res in which:
            h = f.STEP[b["step"]] * f.STEP_RES[res].get(b["step"], 1.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                sp = G3.stats3(res, GG.model_sums(models[res], zero, form_of(b, +h, f.PT_REF)))[0]
                sm = G3.stats3(res, GG.model_sums(models[res], zero, form_of(b, -h, f.PT_REF)))[0]
            d[res] = (sp - sm) / (2.0 * h)
        cols.append(G.flat(d, used))
    return np.array(cols).T


def combos(basis):
    """(coefficients, 12): the twelve parameters of the layer as sums of basis functions."""
    Tm = np.zeros((len(basis), 12))
    for k, b in enumerate(basis):
        if b["odd"]:
            continue
        g = b["bin"] // 4
        if b["kind"] == "a" and b["m"] == 0:
            Tm[k, PARS.index("a_g{}".format(g))] = 1.0
        elif b["kind"] == "kappa" and b.get("j") == 0:
            Tm[k, PARS.index("kappa_g{}".format(g))] = 1.0
        elif b["kind"] == "eps":
            Tm[k, PARS.index("eps_g{}".format(g))] = 1.0
        elif b["kind"] == "d" and b["m"] == 0:
            Tm[k, PARS.index("d_g{}".format(g))] = 1.0
        elif b["kind"] == "d" and b["m"] == 1:
            Tm[k, PARS.index(("s_g{}" if b["sine"] else "c_g{}").format(g))] = 1.0
    return Tm


def tiers(lam):
    lam = np.asarray(lam)
    return {"fixed_by_the_data": int(np.sum(lam >= 9.0)), "partial": int(np.sum((lam > 1.0 / 9.0) & (lam < 9.0))),
            "back_to_the_prior": int(np.sum(lam <= 1.0 / 9.0)), "n": int(lam.size)}


def spectrum(Ja, Jb, cho, prior):
    """Eigenvalues of P^1/2 (Ja^T C^-1 Jb, symmetrised) P^1/2, largest first."""
    F = Ja.T @ sla.cho_solve(cho, Jb)
    F = 0.5 * (F + F.T) * np.outer(prior, prior)
    return np.sort(np.linalg.eigvalsh(F))[::-1]


def main():
    t0 = time.time()
    ctx = g3.context()
    f = ctx["f"]
    cfg = g3.load_cfg("D")
    used, which = cfg["used"], cfg["which"]
    prior12 = np.asarray(cfg["prior"], dtype=np.float64)
    basis, edges = build_basis(f, prior12)
    out = {"run_through": RUN, "configuration": "D", "n_d": cfg["n_d"], "n_statistics": int(cfg["J"].shape[0]), "n_coefficients": len(basis),
           "eta_edges": [float(v) for v in edges], "largest_phi_harmonic": M_MAX,
           "coefficients_by_kind": {k: sum(1 for b in basis if b["kind"] == k) for k in ("a", "d", "kappa", "eps")}}
    print(json.dumps(out, ensure_ascii=False))
    refs = [g3.ref_models("ref1", ctx), g3.ref_models("ref2", ctx)]
    J = []
    for i, r in enumerate(refs):
        t1 = time.time()
        J.append(jac_basis({res: r[res] for res in which}, basis, cfg, f))
        print("J of reference model", i + 1, J[-1].shape, round(time.time() - t1, 1), "s", flush=True)
    np.savez_compressed(os.path.join(HERE, "jacobians.npz"), J1=J[0], J2=J[1], labels=np.array([b["label"] for b in basis]),
                        prior=np.array([b["prior"] for b in basis]))
    if not (np.isfinite(J[0]).all() and np.isfinite(J[1]).all()):
        raise RuntimeError("a derivative is not finite in a used bin")
    cho = sla.cho_factor(np.asarray(cfg["C"], dtype=np.float64))
    prior = np.array([b["prior"] for b in basis])
    Tm = combos(basis)

    # known answer: along the twelve sums the derivative equals the library's J (same model, same steps)
    lib = []
    for r in refs:
        a = {}
        for res in which:
            with np.errstate(divide="ignore", invalid="ignore"):
                a[res] = G3.jac_from(res, GG.plus_minus(r[res], np.zeros(12)))
        lib.append(G.flat(a, used, 2))
    ka = {}
    for i in range(2):
        mine = J[i] @ Tm
        scale = np.sqrt(np.diag(np.asarray(cfg["C"])))[:, None] / prior12[None, :]          # a statistic's error per prior width
        ka["reference_model_{}".format(i + 1)] = {
            "largest_difference_in_errors_of_a_statistic_per_prior_width": q(np.max(np.abs(mine - lib[i]) / scale)),
            "largest_derivative_in_the_same_units": q(np.max(np.abs(lib[i]) / scale)),
            "per_parameter": {p: q(np.max(np.abs(mine[:, k] - lib[i][:, k]) / scale[:, k])) for k, p in enumerate(PARS)}}
    ka["library_J_against_the_stored_J_of_the_configuration"] = q(np.max(np.abs(lib[0] - np.asarray(cfg["J"])) / (np.abs(np.asarray(cfg["J"])).max(axis=0)[None, :])))
    out["known_answer_twelve_sums"] = ka
    print("known answer", json.dumps(ka, ensure_ascii=False), flush=True)

    # spectra
    res_out = {}
    for s in SCALES:
        key = "prior_times_{:.3g}".format(s)
        lam12 = spectrum(lib[0], lib[0], cho, s * prior12)
        lam12x = spectrum(lib[0], lib[1], cho, s * prior12)
        lam = spectrum(J[0], J[0], cho, s * prior)
        lam2 = spectrum(J[1], J[1], cho, s * prior)
        lamx = spectrum(J[0], J[1], cho, s * prior)
        row = {"twelve_parameters": tiers(lam12), "twelve_parameters_cross": tiers(lam12x),
               "basis_reference_model_1": tiers(lam), "basis_reference_model_2": tiers(lam2), "basis_cross": tiers(lamx),
               "basis_cross_negative_eigenvalues_below_minus_one_ninth": int(np.sum(lamx < -1.0 / 9.0)),
               "largest_eigenvalues_cross": [q(v) for v in lamx[:8]], "eigenvalues_cross_around_the_line": [q(v) for v in lamx[(lamx < 30.0) & (lamx > 3.0)][:40]]}
        by_kind = {}
        for kind in ("a", "d", "kappa", "eps"):
            sel = np.array([b["kind"] == kind for b in basis])
            by_kind[kind] = {"alone_cross": tiers(spectrum(J[0][:, sel], J[1][:, sel], cho, s * prior[sel]))}
            for sub, pick in (("even_in_eta", lambda b: not b["odd"]), ("odd_in_eta", lambda b: b["odd"])):
                s2 = np.array([b["kind"] == kind and pick(b) for b in basis])
                if s2.any():
                    by_kind[kind][sub + "_alone_cross"] = tiers(spectrum(J[0][:, s2], J[1][:, s2], cho, s * prior[s2]))
        row["by_kind"] = by_kind
        res_out[key] = row
        print(key, json.dumps({k: row[k] for k in ("twelve_parameters", "basis_reference_model_1", "basis_reference_model_2", "basis_cross")}, ensure_ascii=False), flush=True)
    out["spectra"] = res_out

    # which resonance carries the fixed combinations: Z alone (the J/psi statistics left out)
    nz = 3 * int(np.sum(used["Z"])) if "Z" in which else 0
    if 0 < nz < cfg["J"].shape[0]:
        Cz = np.asarray(cfg["C"])[:nz, :nz]
        choz = sla.cho_factor(Cz)
        out["Z_alone_prior_times_1"] = {"twelve_parameters": tiers(spectrum(lib[0][:nz], lib[1][:nz], choz, prior12)),
                                         "basis_cross": tiers(spectrum(J[0][:nz], J[1][:nz], choz, prior))}
        print("Z alone", json.dumps(out["Z_alone_prior_times_1"], ensure_ascii=False))
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "spectrum.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
