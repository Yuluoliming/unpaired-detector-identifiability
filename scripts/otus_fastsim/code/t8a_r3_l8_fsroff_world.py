# -*- coding: utf-8 -*-
"""T8a-r3 L8: FSR-off + keyed FSR kernel world vs FSR-on world through the
T8a-r C-onia closure flow (U6 pseudo -> O chain -> E chain -> V4 fit).

Arm A (reference): biased_v1 <state>_fsr_biased_v1.npz, exactly the T8a-r
  C-onia sample.  pseudo = one B0 copy per muon (seed 20271401) + acceptance.
Arm B (world'):    biased_v1 <state>_nofsr_biased_v1.npz + one R18-keyed FSR
  kernel entry per event (key = event_key(row index), rep=0,
  purpose="world_kernel"), then the same pseudo/O/E flow with identical seeds.

Both arms use N_os=50, kernel fsr_kernel_v1.npz, V4 Pearson estimator, alpha/n
from V2 (J/psi, psi(2S)) and T8a U4 (Upsilon 1S single CB).  Output:
verify/T8a-r3/L8_fsroff_world.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

from otus_fastsim.anchors import cells as cellgrid          # noqa: E402
from otus_fastsim.anchors import fit as af                 # noqa: E402
from otus_fastsim.anchors.fit import WINDOWS               # noqa: E402
from otus_fastsim.closure.chains import (                  # noqa: E402
    ChainAccumulator, cell_labels, mass_from_kin, run_b0_chain)
from otus_fastsim.closure.embedchain import embed_pairs    # noqa: E402
from otus_fastsim.closure.keyed_rng import event_key       # noqa: E402
from otus_fastsim.closure.keyedchain import sample_entries_keyed  # noqa: E402
from otus_fastsim.closure.pseudo import (                  # noqa: E402
    acceptance_mask, iter_b0_copies, load_b0)
from otus_fastsim.truth.fsr_kernel import FsrKernel        # noqa: E402
from otus_fastsim.truth.rebuild import (                   # noqa: E402
    kin_from_muons, muons_from_kinematics)

N_OS = 50
SEED_PSEUDO_B0 = 20271401     # U6 build_conia seed
SEED_O = 20261107             # U6 O chain seed
SEED_E_EMBED = 20261107       # U6 E embed seed
SEED_E_KERNEL = 20261107      # U6 E per-repetition kernel seed
SEED_E_B0 = 20261108          # U6 E B0 seed
SEED_BOOT = 20271501          # reference V7 bootstrap seed (documented only)

KERNEL_PATH = Path(r"D:\otus_program_data\otus_fastsim\priors") / "fsr_v2" / "fsr_kernel_v1.npz"
V2_PATH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r" / "V2_alpha_n.json"
U4_FITS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_anchor_fits.json"
U4_SHAPE = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a" / "U4_shape_ups1s.json"

REGION_MASS = {"jpsi": 3.0969, "psi2s": 3.686097, "ups1s": 9.4603}
CHAIN_REGION = {"jpsi": "jpsi", "psi2s": "psi2s", "ups1s": "ups"}
DROP = {"jpsi": [], "psi2s": [16], "ups1s": [1, 6, 11, 16]}
STAES = ("jpsi", "psi2s", "ups1s")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stat(path) -> dict:
    p = PROJECT / path
    return {"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size}


def _four_array(mu):
    return np.stack([np.asarray(mu[k], dtype=np.float64) for k in ("e", "px", "py", "pz")], axis=-1)


def _four_dict(v):
    v = np.asarray(v, dtype=np.float64)
    return {"px": v[:, 1], "py": v[:, 2], "pz": v[:, 3], "e": v[:, 0]}


def _concat(chunks):
    if not chunks:
        raise RuntimeError("empty chunk list")
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def load_bias(state, tag):
    p = Path(r"D:\otus_program_data\otus_fastsim\priors") / "biased_v1" / ("%s_%s_biased_v1.npz" % (state, tag))
    d = np.load(p)
    out = {c: np.asarray(d[c], dtype=np.float64)
           for c in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "weight")}
    out["path"] = str(p)
    return out


def build_pseudo(pairs, model, seed=SEED_PSEUDO_B0):
    """One B0 copy per muon (same rng sequentially), acceptance, keep accepted."""
    rng = np.random.default_rng(seed)
    c1 = _concat(list(iter_b0_copies(pairs["pt1"], pairs["eta1"], pairs["phi1"], pairs["q1"],
                                     n_os=1, rng=rng, model=model, chunk=100_000)))
    c2 = _concat(list(iter_b0_copies(pairs["pt2"], pairs["eta2"], pairs["phi2"], pairs["q2"],
                                     n_os=1, rng=rng, model=model, chunk=100_000)))
    acc = acceptance_mask(c1["pt"], c1["eta"], c2["pt"], c2["eta"])
    out = {
        "pt1": pairs["pt1"][acc], "eta1": pairs["eta1"][acc], "phi1": pairs["phi1"][acc],
        "q1": pairs["q1"][acc],
        "pt2": pairs["pt2"][acc], "eta2": pairs["eta2"][acc], "phi2": pairs["phi2"][acc],
        "q2": pairs["q2"][acc], "weight": pairs["weight"][acc],
        "reco_pt1": c1["pt"][acc], "reco_eta1": c1["eta"][acc],
        "reco_phi1": c1["phi"][acc], "reco_q1": c1["q"][acc],
        "reco_pt2": c2["pt"][acc], "reco_eta2": c2["eta"][acc],
        "reco_phi2": c2["phi"][acc], "reco_q2": c2["q"][acc],
    }
    return out, {"n_input": int(pairs["pt1"].size), "n_pseudo": int(acc.sum()),
                 "acceptance": float(acc.mean())}


def build_world_fsroff(pairs, kernel, fallback):
    """world' = FSR-off generator muons dressed with one R18-keyed kernel entry."""
    n = pairs["pt1"].size
    px = pairs["pt1"] * np.cos(pairs["phi1"]) + pairs["pt2"] * np.cos(pairs["phi2"])
    py = pairs["pt1"] * np.sin(pairs["phi1"]) + pairs["pt2"] * np.sin(pairs["phi2"])
    onia_pt = np.hypot(px, py)
    keys = event_key(np.arange(n, dtype=np.int64))
    entries, n_fb = sample_entries_keyed(kernel, onia_pt, keys, 0,
                                         purpose="world_kernel", fallback=fallback)
    v1 = _four_array(muons_from_kinematics(pairs["pt1"], pairs["eta1"], pairs["phi1"]))
    v2 = _four_array(muons_from_kinematics(pairs["pt2"], pairs["eta2"], pairs["phi2"]))
    t1, t2 = kernel.apply_entries(v1, v2, entries)
    k1 = kin_from_muons(_four_dict(t1))
    k2 = kin_from_muons(_four_dict(t2))
    m = mass_from_kin(k1["pt"], k1["eta"], k1["phi"], k2["pt"], k2["eta"], k2["phi"])
    out = {"pt1": k1["pt"], "eta1": k1["eta"], "phi1": k1["phi"], "q1": pairs["q1"],
           "pt2": k2["pt"], "eta2": k2["eta"], "phi2": k2["phi"], "q2": pairs["q2"],
           "weight": pairs["weight"]}
    diag = {"n_events": int(n), "n_fallback": int(n_fb),
            "mass_min": float(m.min()), "mass_max": float(m.max()),
            "mass_mean": float(m.mean()), "mass_std": float(m.std())}
    return out, diag


def run_o(pairs, model, chain_region, seed=SEED_O):
    rng = np.random.default_rng(seed)
    accs = run_b0_chain(pairs["pt1"], pairs["eta1"], pairs["phi1"], pairs["q1"],
                        pairs["pt2"], pairs["eta2"], pairs["phi2"], pairs["q2"],
                        pairs["weight"], n_os=N_OS, rng=rng, model=model,
                        regions=(chain_region,), chunk=10_000)
    return accs[chain_region].finish()


def run_e(pseudo, state, sigma, kernel, model, n_os=N_OS, chunk=200_000):
    region = state
    chain_region = CHAIN_REGION[state]
    sample = embed_pairs(pseudo["reco_pt1"], pseudo["reco_eta1"], pseudo["reco_phi1"],
                         pseudo["reco_q1"], pseudo["reco_pt2"], pseudo["reco_eta2"],
                         pseudo["reco_phi2"], pseudo["reco_q2"],
                         region=region, sigma_by_cell=sigma,
                         rng=np.random.default_rng(SEED_E_EMBED), fsr=None,
                         variant="nominal", mass=REGION_MASS[state])
    q1s = np.asarray(pseudo["reco_q1"], dtype=np.float64)
    q2s = np.asarray(pseudo["reco_q2"], dtype=np.float64)
    acc = ChainAccumulator(chain_region)
    rng_kernel = np.random.default_rng(SEED_E_KERNEL)
    rng_b0 = np.random.default_rng(SEED_E_B0)
    n_sel = int(sample.weight.size)
    for start in range(0, n_sel, chunk):
        stop = min(start + chunk, n_sel)
        sl = slice(start, stop)
        pt1s = np.asarray(sample.truth_pt1[sl], dtype=np.float64)
        eta1s = np.asarray(sample.truth_eta1[sl], dtype=np.float64)
        phi1s = np.asarray(sample.truth_phi1[sl], dtype=np.float64)
        pt2s = np.asarray(sample.truth_pt2[sl], dtype=np.float64)
        eta2s = np.asarray(sample.truth_eta2[sl], dtype=np.float64)
        phi2s = np.asarray(sample.truth_phi2[sl], dtype=np.float64)
        w_s = np.asarray(sample.weight[sl], dtype=np.float64)
        ev_s = np.asarray(sample.event_index[sl], dtype=np.int64)
        for _rep in range(n_os):
            v1 = _four_array(muons_from_kinematics(pt1s, eta1s, phi1s))
            v2 = _four_array(muons_from_kinematics(pt2s, eta2s, phi2s))
            entries = kernel.sample(np.asarray(sample.onia_pt[sl], dtype=np.float64),
                                    rng=rng_kernel)
            v1, v2 = kernel.apply_entries(v1, v2, entries)
            k1 = kin_from_muons(_four_dict(v1))
            k2 = kin_from_muons(_four_dict(v2))
            w_rep = w_s / float(n_os)
            qsrc1 = q1s[sample.event_index[sl]]
            qsrc2 = q2s[sample.event_index[sl]]
            gen1 = list(iter_b0_copies(k1["pt"], k1["eta"], k1["phi"], qsrc1, n_os=1,
                                       rng=rng_b0, model=model, chunk=chunk))
            gen2 = list(iter_b0_copies(k2["pt"], k2["eta"], k2["phi"], qsrc2, n_os=1,
                                       rng=rng_b0, model=model, chunk=chunk))
            for a, b in zip(gen1, gen2):
                good = acceptance_mask(a["pt"], a["eta"], b["pt"], b["eta"])
                if not np.any(good):
                    continue
                t = a["truth_index"][good]
                cells = cell_labels(a["pt"][good], a["eta"][good],
                                    b["pt"][good], b["eta"][good])
                m = mass_from_kin(a["pt"][good], a["eta"][good], a["phi"][good],
                                  b["pt"][good], b["eta"][good], b["phi"][good])
                acc.add(m, cells, w_rep[t], ev_s[t])
    fin = acc.finish()
    fin["weight"] = fin["weight"] * pseudo["weight"][fin["event_index"]]
    return fin, {"n_selected_pairs": n_sel,
                 "n_peak": int(sample.diag.get("n_peak", 0)),
                 "n_sideband": int(sample.diag.get("n_sideband", 0))}


def _collect_sigmas(recs, out):
    """{cell_index: sigma} for **every** cell that has a finite positive sigma.

    The E-chain classification needs a sigma for each populated cell, including
    cells later dropped from the fit (psi2s e3_p1 = cell 16, Upsilon ipt=1 cells).
    The stored U6/V7 E chains used the full table (no usable/physical-range
    filter); those pairs are still excluded from the fit via DROP/keep.  Only
    non-finite or non-positive sigmas are rejected here.
    """
    n = 0
    for info in recs:
        if not isinstance(info, dict) or "nominal" not in info:
            continue
        params = info["nominal"]["params"]
        if isinstance(params, dict):
            if "sigma" in params:
                sigma = float(params["sigma"])
            elif "sigma_1S" in params:
                sigma = float(params["sigma_1S"])
            else:
                continue
        else:
            sigma = float(params[2])
        if not np.isfinite(sigma) or not (sigma > 0.0):
            continue
        out[cellgrid.cell_index(int(info["ieta"]), int(info["ipt"]))] = sigma
        n += 1
    return n


def sigma_table(path, region_key):
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    out = {}
    cells = payload.get("cells")
    n = 0
    if isinstance(cells, dict):
        if region_key in cells and isinstance(cells[region_key], dict):
            n = _collect_sigmas(list(cells[region_key].values()), out)
        if n == 0:
            n = _collect_sigmas(list(cells.values()), out)
    if n == 0 and isinstance(payload.get("data_tables"), dict):
        tab = payload["data_tables"].get(region_key)
        if isinstance(tab, dict):
            n = _collect_sigmas(list(tab["cells"].values()), out)
    if not out:
        raise KeyError("no sigma table for %r" % region_key)
    return out


def alpha_n(state):
    if state == "ups1s":
        with open(U4_SHAPE, "r", encoding="utf-8") as fh:
            fit = json.load(fh)["fit"]
        return float(fit["alpha"]), float(fit["n"]), "T8a U4_shape_ups1s fit"
    with open(V2_PATH, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    fin = payload["states"][state]["final"]
    return float(fin["alpha"]), float(fin["n"]), "T8a-r V2_alpha_n states." + state + ".final"


def chain_hist(gb, w, state, keep, ei=None, mult=None):
    """Per-cell (N_CELLS, nb) counts/sumw2 over the chain's own mass window."""
    chain_region = CHAIN_REGION[state]
    reg = "ups" if state == "ups1s" else state
    lo, hi, bw = WINDOWS[reg]
    nb = int(round((hi - lo) / bw))
    if mult is not None:
        w = w * mult[ei]
    cell = (gb // nb).astype(np.int64)
    b = (gb % nb).astype(np.int64)
    counts = np.zeros((cellgrid.N_CELLS, nb))
    sumw2 = np.zeros((cellgrid.N_CELLS, nb))
    np.add.at(counts, (cell, b), w)
    np.add.at(sumw2, (cell, b), w * w)
    m = np.isin(cell, keep)
    return counts, sumw2, m


def _fit_payload(res):
    p = np.asarray(res.params, dtype=np.float64)
    return {"ok": True, "names": list(res.names),
            "params": [float(x) for x in p],
            "chi2_ndf": float(res.chi2_ndf), "objective": float(res.objective),
            "converged": bool(res.converged),
            "at_bound": {str(k): bool(v) for k, v in res.at_bound.items()},
            "sigma": float(p[2]), "mu": float(p[1])}


def fit_one(counts, sumw2, state, alpha, n, sigma0):
    region = "ups1s" if state == "ups1s" else state
    try:
        res = af.fit_weighted_sim(counts, sumw2, region, alpha=alpha, n=n,
                                  background="quadratic", sigma0=sigma0)
        return _fit_payload(res)
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": repr(exc)}


def fit_multi(counts, sumw2, state, alpha, n, sigma0s):
    region = "ups1s" if state == "ups1s" else state
    try:
        res = af.multi_start(af.fit_weighted_sim, counts, sumw2, region, alpha=alpha,
                             n=n, background="quadratic", sigma0s=tuple(sigma0s))
        out = _fit_payload(res)
        if isinstance(res.extra, dict):
            out["sigma0_best"] = res.extra.get("sigma0_best")
        return out
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": repr(exc)}


def rel_pair(o, e):
    if not o.get("ok") or not e.get("ok"):
        return {"rel_mu_pct": None, "rel_sigma_pct": None}
    return {"rel_mu_pct": 100.0 * (e["mu"] - o["mu"]) / o["mu"],
            "rel_sigma_pct": 100.0 * (e["sigma"] - o["sigma"]) / o["sigma"]}


def _summary(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    out = {"n": int(x.size), "mean": float(x.mean())}
    if x.size > 1:
        out["sd"] = float(x.std(ddof=1))
    out["q16"] = float(np.quantile(x, 0.16))
    out["q84"] = float(np.quantile(x, 0.84))
    return out


def _ups_slice(state, counts, sumw2):
    if state != "ups1s":
        return counts, sumw2
    lo, hi, bw = WINDOWS["ups"]
    slo, shi, sbw = WINDOWS["ups1s"]
    i0 = int(round((slo - lo) / bw))
    i1 = i0 + int(round((shi - slo) / sbw))
    return counts[:, i0:i1], sumw2[:, i0:i1]


def bootstrap_arm(o, e, state, keep, alpha, nn, s0o, s0e, base_mu, base_sig,
                  n_boot, seed):
    """Event-level paired bootstrap of the merged O/E fit for one arm.

    Event index = row of the arm's pseudo sample (the same mult vector is applied
    to both legs, following the T8a-r V7 comparison).  Each replica is refit from
    the full-sample sigma0 of the corresponding leg (single LM start).
    """
    n_events = int(max(int(o["event_index"].max()), int(e["event_index"].max())) + 1)
    rng = np.random.default_rng(seed)
    p = np.full(n_events, 1.0 / n_events)
    rel_mu, rel_sig = [], []
    for _ in range(n_boot):
        mult = rng.multinomial(n_events, p)
        oc, ov, _ = chain_hist(o["global_bin"], o["weight"], state, keep,
                               o["event_index"], mult)
        ec, ev, _ = chain_hist(e["global_bin"], e["weight"], state, keep,
                               e["event_index"], mult)
        oc, ov = _ups_slice(state, oc, ov)
        ec, ev = _ups_slice(state, ec, ev)
        fo = fit_one(oc[keep].sum(0), ov[keep].sum(0), state, alpha, nn, s0o)
        fe = fit_one(ec[keep].sum(0), ev[keep].sum(0), state, alpha, nn, s0e)
        rel_mu.append(100.0 * (fo["mu"] - base_mu) / base_mu if fo.get("ok") else np.nan)
        rel_sig.append(100.0 * (fe["sigma"] - base_sig) / base_sig if fe.get("ok") else np.nan)
    return {"n_boot": int(n_boot), "seed": int(seed), "n_events": n_events,
            "definition": "multinomial over pseudo-event rows, same mult both legs, "
                          "refit from full-sample sigma0; rel to full-sample O",
            "rel_mu_pct": _summary(rel_mu), "rel_sigma_pct": _summary(rel_sig),
            "rel_mu_pct_list": [float(x) for x in rel_mu],
            "rel_sigma_pct_list": [float(x) for x in rel_sig]}


def v7_reference(state):
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r" / ("V7_closure_%s.json" % state)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    cases = d.get("cases", {})
    want = {"jpsi": "conia_jpsi_v7nominal", "psi2s": "conia_psi2s_v7nominal",
            "ups1s": "conia_ups1s_nos50"}[state]
    case = cases.get(want)
    if case is None:
        cand = sorted(k for k in cases if k.startswith("conia_%s_" % state))
        if not cand:
            return None
        want = cand[0]
        case = cases[want]
    m = case.get("merged", {})
    return {"file": str(path.relative_to(PROJECT)), "case": want,
            "n_events": case.get("n_events"),
            "cell_drop": case.get("drop_cells"),
            "rel_mu_pct": m.get("rel_mu_pct"), "rel_sigma_pct": m.get("rel_sigma_pct"),
            "mu_O": m.get("mu_O"), "mu_E": m.get("mu_E"),
            "sigma_O": m.get("sigma_O"), "sigma_E": m.get("sigma_E")}


def main():
    global N_OS
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="jpsi,psi2s,ups1s")
    ap.add_argument("--n-os", type=int, default=N_OS)
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/L8_fsroff_world.json")
    ap.add_argument("--tag", default="l8")
    ap.add_argument("--append", action="store_true", help="extend an existing JSON")
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--boot-seed", type=int, default=20271801)
    args = ap.parse_args()
    N_OS = int(args.n_os)
    states = [s.strip() for s in args.states.split(",") if s.strip()]
    t_all = time.time()

    model = load_b0()
    kpath = str(KERNEL_PATH)
    kernels = {}
    fallbacks = {}
    for s in states:
        kern_state = "ups1s" if s == "ups1s" else s
        kernels[s] = FsrKernel.load(kpath, state=kern_state, variant="nominal")
        fallbacks[s] = FsrKernel.load(kpath, state=kern_state, variant="single")

    inputs = [stat("D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"),
              stat("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json"),
              stat("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json"),
              stat("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_shape_ups1s.json")]
    for s in states:
        inputs.append(stat("D:/otus_program_data/otus_fastsim/priors/biased_v1/%s_fsr_biased_v1.npz" % s))
        inputs.append(stat("D:/otus_program_data/otus_fastsim/priors/biased_v1/%s_nofsr_biased_v1.npz" % s))
    refs = []
    for s in ("jpsi", "psi2s", "ups1s"):
        p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_%s.json" % s
        if (PROJECT / p).exists():
            refs.append(stat(p))
    stored = []
    for s in states:
        for rel in ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_%s.npz" % s,
                    "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_%s.npz" % s):
            if (PROJECT / rel).exists():
                stored.append(stat(rel))
        pat = list((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure")).glob("chain_e_*%s_v7_nominal_nominal.npz" % s))
        for p in pat:
            stored.append(stat(str(p.relative_to(PROJECT))))

    payload = {
        "task": "T8a-r3", "step": "L8",
        "title": "FSR-off + R18 kernel world' vs FSR-on world through the T8a-r C-onia flow",
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "definition": ("Arm A = biased_v1 <state>_fsr sample (T8a-r C-onia world); "
                       "Arm B = biased_v1 <state>_nofsr sample dressed with one R18-keyed "
                       "FSR kernel entry per event (key=event_key(row index), rep=0, "
                       "purpose=world_kernel). Both arms then run the identical U6 flow: "
                       "one B0 copy per muon + acceptance (pseudo), O chain B0 x N_os, "
                       "E chain embed(peak/sideband)+rebuild at m_PDG+fresh kernel+B0 x N_os, "
                       "V4 Pearson fit. Difference = arm B - arm A."),
        "approximation": False,
        "deviations": [],
        "inputs": inputs, "reference_inputs": refs, "validation_references": stored,
        "settings": {
            "n_os": N_OS, "seed_pseudo_b0": SEED_PSEUDO_B0, "seed_o_chain": SEED_O,
            "seed_e_embed": SEED_E_EMBED, "seed_e_kernel": SEED_E_KERNEL,
            "seed_e_b0": SEED_E_B0, "seed_bootstrap_reference": SEED_BOOT,
            "kernel_path": str(KERNEL_PATH), "kernel_variant": "nominal",
            "fallback_variant": "single", "mass_rebuild_arm_E": REGION_MASS,
            "world_kernel_key": "event_key(np.arange(n)); biased_v1 npz has no event_id column",
            "estimator": "V4 simulation-side Pearson chi2, quadratic background",
            "cell_grid": "D48 onia cells (ieta 0-3 x ipt 1-3)",
        },
        "states": {},
        "wall_s": None,
    }
    outpath = PROJECT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    if args.append and outpath.exists():
        with open(outpath, "r", encoding="utf-8") as fh:
            old = json.load(fh)
        old.setdefault("states", {}).update(payload["states"])
        old.setdefault("inputs", [])
        known = {x["path"] for x in old["inputs"]}
        old["inputs"].extend([x for x in payload["inputs"] if x["path"] not in known])
        payload = old

    for state in states:
        t0 = time.time()
        print("=== state", state, flush=True)
        kern = kernels[state]
        fb = fallbacks[state]
        a = load_bias(state, "fsr")
        b = load_bias(state, "nofsr")
        sigma_src = U4_FITS if state == "ups1s" else V2_PATH
        sigma = sigma_table(str(sigma_src), state)
        alpha, nn, alpha_src = alpha_n(state)
        keep = [cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for("onia")
                if cellgrid.cell_index(i, j) not in DROP[state]]
        res = {"alpha": alpha, "n": nn, "alpha_source": alpha_src,
               "sigma_source": str(sigma_src), "sigma_by_cell": {str(k): v for k, v in sigma.items()},
               "drop_cells": DROP[state], "cells_used": keep,
               "window_MeV": list(WINDOWS["ups" if state == "ups1s" else state])}

        armres = {}
        for arm, pairs_in in (("A_fsr_on", a), ("B_fsroff_kernel", b)):
            ta = time.time()
            if arm == "A_fsr_on":
                world = {k: pairs_in[k] for k in
                         ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "weight")}
                wdiag = {"n_events": int(world["pt1"].size), "kernel": "FSR already in sample"}
            else:
                world, wdiag = build_world_fsroff(pairs_in, kern, fb)
            pseudo, pdiag = build_pseudo(world, model)
            if arm == "A_fsr_on":
                np.savez(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / ("l8_pseudo_A_%s.npz" % state),
                         weight=pseudo["weight"].astype(np.float64),
                         pt1=pseudo["pt1"].astype(np.float64),
                         reco_pt1=pseudo["reco_pt1"].astype(np.float64),
                         reco_q1=pseudo["reco_q1"].astype(np.float64))
            o = run_o(pseudo, model, CHAIN_REGION[state])
            e, ediag = run_e(pseudo, state, sigma, kern, model)
            # histograms + fits
            o_counts, o_w2, _ = chain_hist(o["global_bin"], o["weight"], state, keep)
            e_counts, e_w2, _ = chain_hist(e["global_bin"], e["weight"], state, keep)
            if state == "ups1s":
                lo, hi, bw = WINDOWS["ups"]
                slo, shi, sbw = WINDOWS["ups1s"]
                i0 = int(round((slo - lo) / bw))
                i1 = i0 + int(round((shi - slo) / sbw))
                o_counts = o_counts[:, i0:i1]
                o_w2 = o_w2[:, i0:i1]
                e_counts = e_counts[:, i0:i1]
                e_w2 = e_w2[:, i0:i1]
            mo_fit = fit_multi(o_counts[keep].sum(0), o_w2[keep].sum(0), state, alpha, nn,
                               (0.05, 0.10, 0.20, 0.30) if state == "ups1s"
                               else (0.02, 0.03, 0.04, 0.05))
            me_fit = fit_multi(e_counts[keep].sum(0), e_w2[keep].sum(0), state, alpha, nn,
                               (0.05, 0.10, 0.20, 0.30) if state == "ups1s"
                               else (0.02, 0.03, 0.04, 0.05))
            merged = {"O": mo_fit, "E": me_fit}
            merged.update(rel_pair(mo_fit, me_fit))
            # V7-reproduction start (documented): jpsi single 0.02 both legs,
            # psi2s O 0.03 / E 0.02, ups = the multi_start above.
            v7 = None
            if state == "jpsi":
                s0o, s0e = 0.02, 0.02
            elif state == "psi2s":
                s0o, s0e = 0.03, 0.02
            else:
                s0o = s0e = None
            if s0o is not None:
                o_s = fit_one(o_counts[keep].sum(0), o_w2[keep].sum(0), state, alpha, nn, s0o)
                e_s = fit_one(e_counts[keep].sum(0), e_w2[keep].sum(0), state, alpha, nn, s0e)
                v7 = {"O": o_s, "E": e_s}
                v7.update(rel_pair(o_s, e_s))
            # per-cell (single start at the merged multi-start width)
            per_cell = {}
            s0c = float(merged["O"]["params"][2]) if merged["O"].get("ok") else 0.02
            for c in keep:
                oc = fit_one(o_counts[c], o_w2[c], state, alpha, nn, s0c)
                ec = fit_one(e_counts[c], e_w2[c], state, alpha, nn, s0c)
                d = {"n_entries_O": int(np.count_nonzero(o_counts[c])),
                     "n_entries_E": int(np.count_nonzero(e_counts[c])), "O": oc, "E": ec}
                d.update(rel_pair(oc, ec))
                per_cell[str(c)] = d
            base = v7 if v7 else merged
            boot = None
            if base["O"].get("ok") and base["E"].get("ok") and args.n_boot > 0:
                boot = bootstrap_arm(o, e, state, keep, alpha, nn,
                                     float(base["O"]["params"][2]),
                                     float(base["E"]["params"][2]),
                                     float(base["O"]["mu"]), float(base["O"]["sigma"]),
                                     int(args.n_boot), int(args.boot_seed))
            armres[arm] = {"timing_s": round(time.time() - ta, 1),
                           "world": wdiag, "pseudo": pdiag, "E": ediag,
                           "bootstrap": boot,
                           "n_entries_O": int(o["global_bin"].size),
                           "n_entries_E": int(e["global_bin"].size),
                           "sumw_O": float(o["weight"].sum()),
                           "sumw_E": float(e["weight"].sum()),
                           "merged": merged, "v7style": v7, "per_cell": per_cell}
            np.savez(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / ("l8_chain_o_%s_%s.npz" % (state, arm[0])),
                     global_bin=o["global_bin"].astype(np.int32),
                     event_index=o["event_index"].astype(np.int64),
                     weight=o["weight"].astype(np.float64))
            np.savez(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / ("l8_chain_e_%s_%s.npz" % (state, arm[0])),
                     global_bin=e["global_bin"].astype(np.int32),
                     event_index=e["event_index"].astype(np.int64),
                     weight=e["weight"].astype(np.float64))

        # validation against the stored U6 chains (arm A only)
        val = {}
        try:
            sp = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure") / ("conia_pseudo_%s.npz" % state)
            if sp.exists():
                d = np.load(sp)
                val["pseudo_n_stored"] = int(d["reco_pt1"].size)
                val["pseudo_n_rebuilt"] = int(armres["A_fsr_on"]["pseudo"]["n_pseudo"])
                mine = np.load(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / ("l8_pseudo_A_%s.npz" % state))
                val["pseudo_weights_allclose"] = bool(np.allclose(d["weight"], mine["weight"]))
                val["pseudo_pt1_allclose"] = bool(np.allclose(d["reco_pt1"], mine["reco_pt1"]))
            op = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure") / ("chain_o_conia_%s.npz" % state)
            if op.exists():
                d = np.load(op)
                key = CHAIN_REGION[state] + "__"
                val["chain_o_n_stored"] = int(d[key + "global_bin"].size)
                val["chain_o_n_armA"] = int(armres["A_fsr_on"]["n_entries_O"])
                val["chain_o_sumw_stored"] = float(d[key + "weight"].astype(np.float64).sum())
                val["chain_o_sumw_armA"] = float(armres["A_fsr_on"]["sumw_O"])
        except Exception as exc:
            val["error"] = repr(exc)
        ent = list((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure")).glob("chain_e_*%s_v7_nominal_nominal.npz" % state))
        if ent:
            d = np.load(ent[0])
            val["chain_e_file"] = str(ent[0].relative_to(PROJECT))
            val["chain_e_n_stored"] = int(d["global_bin"].size)
            val["chain_e_n_armA"] = int(armres["A_fsr_on"]["n_entries_E"])
            val["chain_e_sumw_stored"] = float(d["weight"].astype(np.float64).sum())
            val["chain_e_sumw_armA"] = float(armres["A_fsr_on"]["sumw_E"])

        # differences B - A
        diff = {}
        for name, key in (("rel_mu_pct", "rel_mu_pct"), ("rel_sigma_pct", "rel_sigma_pct")):
            if armres["A_fsr_on"]["merged"].get(key) is not None and \
               armres["B_fsroff_kernel"]["merged"].get(key) is not None:
                diff["d_" + name] = (armres["B_fsroff_kernel"]["merged"][key]
                                     - armres["A_fsr_on"]["merged"][key])
        for field in ("mu", "sigma"):
            a_, b_ = armres["A_fsr_on"]["merged"]["O"], armres["B_fsroff_kernel"]["merged"]["O"]
            if a_.get("ok") and b_.get("ok"):
                diff["d_O_" + field] = b_[field] - a_[field]
            a_, b_ = armres["A_fsr_on"]["merged"]["E"], armres["B_fsroff_kernel"]["merged"]["E"]
            if a_.get("ok") and b_.get("ok"):
                diff["d_E_" + field] = b_[field] - a_[field]
        if armres["A_fsr_on"]["v7style"] and armres["B_fsroff_kernel"]["v7style"]:
            v = {}
            for key in ("rel_mu_pct", "rel_sigma_pct"):
                if armres["B_fsroff_kernel"]["v7style"].get(key) is not None:
                    v["d_" + key] = (armres["B_fsroff_kernel"]["v7style"][key]
                                     - armres["A_fsr_on"]["v7style"][key])
            diff["v7style"] = v
        res["arms"] = armres
        res["difference"] = diff
        res["validation"] = val
        ref7 = v7_reference(state)
        res["documented_reference_v7"] = ref7 or {
            "jpsi": {"rel_mu_pct": -0.02333, "rel_sigma_pct": 5.30572},
            "psi2s": {"rel_mu_pct": -0.02203, "rel_sigma_pct": 4.87666},
            "ups1s": {"rel_mu_pct": -0.00293, "rel_sigma_pct": 0.42650},
        }[state]
        if armres["A_fsr_on"].get("bootstrap") and armres["B_fsroff_kernel"].get("bootstrap"):
            bd = {}
            for key, list_key in (("d_rel_mu_pct", "rel_mu_pct_list"),
                                  ("d_rel_sigma_pct", "rel_sigma_pct_list")):
                xa = np.asarray(armres["A_fsr_on"]["bootstrap"][list_key], dtype=np.float64)
                xb = np.asarray(armres["B_fsroff_kernel"]["bootstrap"][list_key], dtype=np.float64)
                bd[key] = _summary(xb - xa)
            bd["pairing"] = ("independent samples (biased_v1 fsr vs nofsr); replica index "
                             "pairing is arbitrary, so this is an unpaired difference "
                             "distribution, not an event-paired one")
            diff["bootstrap_difference_unpaired"] = bd
        res["wall_s"] = round(time.time() - t0, 1)
        payload["states"][state] = res
        payload["wall_s"] = round(time.time() - t_all, 1)
        with open(outpath, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, allow_nan=True)
        print(json.dumps({"state": state, "A": armres["A_fsr_on"]["merged"].get("rel_sigma_pct"),
                          "B": armres["B_fsroff_kernel"]["merged"].get("rel_sigma_pct"),
                          "diff": diff, "wall_s": res["wall_s"]}, indent=1, allow_nan=True), flush=True)

    payload["output"] = {"path": str(outpath), "bytes": outpath.stat().st_size}
    payload["script"] = stat("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_l8_fsroff_world.py")
    payload["wall_s"] = round(time.time() - t_all, 1)
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, allow_nan=True)
    print("written", outpath, "wall_s", payload["wall_s"])


if __name__ == "__main__":
    main()
