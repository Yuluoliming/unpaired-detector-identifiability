# -*- coding: utf-8 -*-
"""Kit for an independent second implementation of what the FORMAL run G3-r did (not for the second implementer
to read).

Four pseudo-experiments of G3-r are made again from their formal seeds, on the device, with the formal libraries:
    K_zero b=0, K_a_g0_1 b=3, K_kappa_g1_2 b=7 (configuration K), S_d_g0_3 b=11 (configuration S, small sample).
None of them triggered a recomputation of J; all converged in 2 fits.
 step "check":  each is fitted again here (g3fit3_gpu.one_pe) and compared with the row stored by the formal run
                (theta_hat, chi2, n_fits).  This shows the seeds and chunk sizes below give the formal draws.
 step "inputs": the kernel draws of the pseudo-data and of the model of each pseudo-experiment are written out,
                in the format of the kit of 2026-11-26, and the second reference model (for the expected centre of
                K_a_g0_1 and S_d_g0_3).  Every chunk written is compared with the library's own chunk of the same
                seed (residual, centre, reconstructed eta, cos of the opening angle in phi, charge, generator pT).
 step "hashes": sha256 of every input file, to task_book/REV13_payload and task_book/REV14_payload.
 step "compare <folder>": after a second implementation has written answers.npz into <folder>: its numbers against
                the formal run's stored rows and S4_runs.json; and its S_obs against the first implementation's.

What the second implementation does from the frozen text: the layer, the cells and bins, the statistics, the fit of
6.3 with the given J, C and prior, chi2, pull; and the expected centre of 6.4.  Given as numbers from the formal
configuration: J, C, the prior widths, sqrt(diag V_tot), the table of used bins.  Not covered by this kit: the
recomputation of J, the midpoint of deviation D1, the four forms, the building of the configuration at the formal
size (covered at small size by the kit of 2026-11-26), the 200 models of V_m.

usage: python -B make_kit.py check | inputs | hashes | compare <folder>
"""
import glob
import hashlib
import json
import os
import sys

os.environ["G3FIT3_SMOKE"] = "1"
os.environ["G3FIT3_GPU_RNG"] = "torch"
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
import g3fit as G  # noqa: E402
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402

PARTS = os.path.join(ROOT, "studies", "G3-r", "parts")
RUNS_JSON = os.path.join(ROOT, "studies", "G3-r", "S4_runs.json")
OUT = "D:/otus_program_data/g3r_review_kit/inputs"
PARS = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1")
PES = (("K_zero", 0), ("K_a_g0_1", 3), ("K_kappa_g1_2", 7), ("S_d_g0_3", 11))
CENTRES = ("K_a_g0_1", "S_d_g0_3")
SEED_REF2 = 81202001
MU = ("q", "pt_gen", "eta_gen", "phi_gen", "r", "center", "eta_reco", "phi_reco")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cfg(name):
    with np.load(os.path.join(PARTS, "config_{}.npz".format(name)), allow_pickle=False) as z:
        c = {k: z[k] for k in z.files}
    c["which"], c["n_d"] = str(c["which"]), json.loads(str(c["n_d"]))
    c["used"] = {r: c["used_" + r] for r in c["which"]}
    return c


def stored(run, b):
    files = sorted(glob.glob(os.path.join(PARTS, "pe_{}_*.npz".format(run))))
    for p in files:
        with np.load(p) as z:
            k = np.flatnonzero(z["b"] == b)
            if k.size:
                return {key: z[key][k[0]] for key in ("theta_hat", "chi2", "n_fits", "converged", "recomputed", "n_dropped", "err")}
    raise RuntimeError("no stored row")


def context():
    GG.setup()
    pools = {"Z": G3.load_pool_z(os.path.join(PARTS, "pool_Z.npz")), "J": G3.pool_j()}
    if tuple(G.names()) != PARS:
        raise RuntimeError("parameter order")
    with open(RUNS_JSON, encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    return pools, {r: GG.pool_to_device(pools[r]) for r in pools}, runs


def export_chunk(res, P, idx, seed):
    """The arrays of one chunk as g3fit3_gpu.make_chunk makes them, with the reconstructed phi kept; compared with
    the library's own chunk of the same seed."""
    S = GG.S
    f, k, n0, n = S["f"], S["kernel"], P["n"], int(idx.size)
    ti = GG.t(np.asarray(idx, dtype=np.int64))
    two = torch.cat([ti, n0 + ti])
    q, pt, gpt, eta, phi = (P[key][two] for key in ("q", "pt", "gpt", "eta", "phi"))
    rot, fe, swap, tz = GG.random_inputs(n, seed, f.CHARGE_SYMMETRIC[res])
    eta = (eta.to(torch.float64) * fe).to(torch.float32)
    phi = (torch.remainder(phi.to(torch.float64) + rot + np.pi, 2.0 * np.pi) - np.pi).to(torch.float32)
    if swap is not None:
        q = (q.to(torch.int64) * swap).to(torch.int8)
    with torch.no_grad():
        out = k(q, pt, eta, phi, tz)
        ptk = out["pt_reco"].to(torch.float64)
        vk = ptk > 0.0
        r = torch.where(vk, gpt / torch.where(vk, ptk, torch.ones_like(ptk)) - 1.0, torch.full_like(gpt, -2.0))
        eta_r, phi_r = out["eta_reco"].to(torch.float64), out["phi_reco"].to(torch.float64)
        center = k.rk_from_u(q, pt, eta, phi, torch.full((2 * n,), 0.5, dtype=torch.float32, device=S["dev"])).to(torch.float64)
        ch = GG.make_chunk(res, P, idx, seed)
        same = bool(torch.equal(ch["r"], r) and torch.equal(ch["center"], center) and torch.equal(ch["eta_r"], eta_r) and torch.equal(ch["q"], q)
                    and torch.equal(ch["gpt"], gpt) and torch.equal(ch["cdphi"], torch.cos(phi_r[:n] - phi_r[n:])))
    if not same:
        raise RuntimeError("a written chunk is not the library's chunk")
    c = lambda x, dt: x.cpu().numpy().astype(dt)
    arr = {"q": c(q, np.int8), "pt_gen": c(gpt, np.float64), "eta_gen": c(eta, np.float64), "phi_gen": c(phi, np.float64), "r": c(r, np.float64),
           "center": c(center, np.float64), "eta_reco": c(eta_r, np.float64), "phi_reco": c(phi_r, np.float64)}
    del ch, out, tz
    return arr, n


def export_model(res, P, idx, seed, n_rep, weights=None):
    """g3fit3_gpu.make_model chunk by chunk (same seeds, same chunk size), written as arrays per muon (first muons
    of all pair-draws, then second muons) and one weight per pair-draw."""
    cp = min(G3.COPIES[res], n_rep)
    seed = [int(v) for v in seed]
    pid = np.tile(np.arange(idx.size), cp)
    first, second, w = {k: [] for k in MU}, {k: [] for k in MU}, []
    for k in range(n_rep // cp):
        for p, lo in enumerate(range(0, pid.size, GG.PIECE)):
            sl = pid[lo:lo + GG.PIECE]
            arr, n = export_chunk(res, P, idx[sl], seed + [k, p])
            for key in MU:
                first[key].append(arr[key][:n])
                second[key].append(arr[key][n:])
            w.append(np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)[sl])
    out = {key: np.concatenate(first[key] + second[key]) for key in MU}
    out["weight"] = np.concatenate(w)
    out["n_pair_draws"] = np.int64(out["weight"].size)
    out["n_generator_pairs"], out["draws_per_pair"] = np.int64(idx.size), np.int64((n_rep // cp) * cp)
    out["sum_of_pair_weights"] = np.float64(idx.size if weights is None else np.sum(weights))
    torch.cuda.empty_cache()
    return out


def step_check():
    pools, P, runs = context()
    res = {}
    for run, b in PES:
        cfg = load_cfg(runs[run]["cfg"])
        r = GG.one_pe(cfg, {k: P[k] for k in cfg["which"]}, np.asarray(runs[run]["theta"], dtype=np.float64), [int(runs[run]["seed"]), b], None, recompute=None)
        s = stored(run, b)
        d = float(np.max(np.abs(r["theta_hat"] - s["theta_hat"]) / s["err"]))
        res["{}_{}".format(run, b)] = {"theta_hat_largest_difference_in_errors": d, "chi2_here": float(r["chi2"]), "chi2_stored": float(s["chi2"]),
                                       "n_fits_here": int(r["n_fits"]), "n_fits_stored": int(s["n_fits"]), "stored_recomputed": bool(s["recomputed"]),
                                       "reproduced": bool(d < 1e-9 and abs(r["chi2"] - s["chi2"]) < 1e-6 and int(r["n_fits"]) == int(s["n_fits"]))}
        print(run, b, json.dumps(res["{}_{}".format(run, b)]), flush=True)
    with open(os.path.join(HERE, "check_reproduction.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def step_inputs():
    pools, P, runs = context()
    os.makedirs(OUT, exist_ok=False)
    for run, b in PES:
        cfg = load_cfg(runs[run]["cfg"])
        seed = [int(runs[run]["seed"]), b]
        folder = os.path.join(OUT, "pe_{}_{}".format(run, b))
        os.makedirs(folder)
        for i, r in enumerate(cfg["which"]):
            idx = G3.draw_pairs(pools[r], cfg["n_d"][r], np.random.default_rng(seed + [1, i] + [5]))
            np.savez(os.path.join(folder, "data_{}.npz".format(r)), **export_model(r, P[r], idx, seed + [1, i], 1))
            idx = G3.draw_pairs(pools[r], pools[r]["n"], np.random.default_rng(seed + [2, i] + [5]))
            np.savez(os.path.join(folder, "model_{}.npz".format(r)), **export_model(r, P[r], idx, seed + [2, i], G3.N_REP[r]))
            print(run, b, r, "written", flush=True)
        np.savez(os.path.join(folder, "task.npz"), parameter_names=np.array(PARS), theta_star=np.asarray(runs[run]["theta"], dtype=np.float64),
                 m=np.asarray(runs[run]["m"], dtype=np.float64), n_d_Z=np.int64(cfg["n_d"]["Z"]), n_d_J=np.int64(cfg["n_d"]["J"]),
                 J=cfg["J"], C=cfg["C"], prior_sigma=cfg["prior"], sqrt_diag_V_tot=np.sqrt(np.diag(cfg["V_tot"])), used_Z=cfg["used_Z"], used_J=cfg["used_J"],
                 configuration=np.array(runs[run]["cfg"]))
    for i, r in enumerate(("Z", "J")):
        pool = pools[r]
        wts = pool["w"] if "w" in pool and not np.all(pool["w"] == 1.0) else None
        np.savez(os.path.join(OUT, "ref2_{}.npz".format(r)), **export_model(r, P[r], np.arange(pool["n"]), [SEED_REF2, i], G3.N_REP[r], wts))
        print("ref2", r, "written", flush=True)
    print("bytes", sum(os.path.getsize(p) for p in glob.glob(os.path.join(OUT, "**", "*.npz"), recursive=True)))


def step_hashes():
    files = sorted(glob.glob(os.path.join(OUT, "**", "*.npz"), recursive=True))
    lines = ["{}  {}".format(sha(p), os.path.relpath(p, os.path.dirname(OUT)).replace("\\", "/")) for p in files]
    for rev in ("REV13", "REV14"):
        d = os.path.join(ROOT, "task_book", rev + "_payload")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "inputs_sha256.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(rev, sha(os.path.join(d, "inputs_sha256.txt")), len(lines))


def step_compare(folder):
    with open(RUNS_JSON, encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    with np.load(os.path.join(folder, "answers.npz"), allow_pickle=False) as z:
        ans = {k: z[k] for k in z.files}
    GG.setup()
    pools = {"Z": G3.load_pool_z(os.path.join(PARTS, "pool_Z.npz")), "J": G3.pool_j()}
    P = {r: GG.pool_to_device(pools[r]) for r in pools}
    out = {"answers": folder, "pseudo_experiments": {}, "centres": {}}
    for run, b in PES:
        tag = "{}_{}".format(run, b)
        cfg, s = load_cfg(runs[run]["cfg"]), stored(run, b)
        seed, theta = [int(runs[run]["seed"]), b], np.asarray(runs[run]["theta"], dtype=np.float64)
        obs = G.flat({r: GG.pseudo_data(r, P[r], cfg["n_d"][r], theta, seed + [1, i]) for i, r in enumerate(cfg["used"])}, cfg["used"])
        sd = np.sqrt(np.diag(cfg["C"]))
        row = {"S_obs_largest_difference_in_statistical_errors": float(np.max(np.abs(ans["S_obs_" + tag] - obs) / sd)),
               "theta_hat_largest_difference_in_errors": float(np.max(np.abs(ans["theta_hat_" + tag] - s["theta_hat"]) / s["err"])),
               "chi2": [float(ans["chi2_" + tag]), float(s["chi2"])], "n_fits": [int(ans["n_fits_" + tag]), int(s["n_fits"])],
               "pull_largest_difference": float(np.max(np.abs(ans["pull_" + tag] - (s["theta_hat"] - np.asarray(runs[run]["m"])) / s["err"])))}
        out["pseudo_experiments"][tag] = row
        print(tag, json.dumps(row))
    for run in CENTRES:
        cfg = load_cfg(runs[run]["cfg"])
        err = np.sqrt(np.diag(cfg["V_tot"]))
        row = {"m_largest_difference_in_errors": float(np.max(np.abs(ans["m_" + run] - np.asarray(runs[run]["m"])) / err)),
               "centre_fits": [int(ans["m_n_fits_" + run]), int(runs[run]["centre_fits"])]}
        out["centres"][run] = row
        print(run, json.dumps(row))
    with open(os.path.join(HERE, "compare_{}.json".format(os.path.basename(os.path.normpath(folder)))), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "compare":
        step_compare(sys.argv[2])
    else:
        {"check": step_check, "inputs": step_inputs, "hashes": step_hashes}[step]()
