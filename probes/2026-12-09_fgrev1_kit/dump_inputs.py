# -*- coding: utf-8 -*-
"""FGREV1: dump of the inputs and the reference products of the fine-grid solve (probe; the pass-1 solve wants the GPU).

Label: probe; my implementation (the existing code is imported, nothing is re-implemented here except the bookkeeping
of what is written).  The target is the run "main_n2.0" of probes/2026-12-09_global_track_rule/gt_run.py:
    window n = 2 sigma68 (index 2), Z data "_glob" (both muons have a global track), same-sign factor 1.75,
    Z model weight x pass probability, J/psi data "_rule" and model weight x eps, direction term on, shrink on,
    scale prior "wide", two passes (rows from the kernel's random part; rows at the pass-1 solution).

What is written (D:/otus_program_data/fgrev1_kit/, or .../smoke/ with --smoke):
  inputs/            what the second implementer receives (nothing from the kernel is needed: the per-pair arrays
                     are the kernel's outputs, stored by nc_extract.py / nj_extract.py on 2026-12-03)
      Z/*.npy, J/*.npy      per pair arrays (float64 unless noted), see SPEC.md section 1
      Z_data.npz, J_data.npz    data sums summed over the ten folds, window table, constants of the block
      prior.npz             the prior matrix (COO) and its parts; scale.npy; functionals_A.npy
      x_stored.npy          the stored solution (pass 2) of main_n2.0 ; x_pass1.npy the pass-1 solution
      config.json           constants and names
  reference/         what the existing code computes (never given to the implementer before he has written his output)
      ref_pairs.npz         row of every pair, pass 1 and pass 2 (int16)
      ref_blocks.npz        valid rows, groups, data rows, windows, model statistics at x = 0 and at the stored solution
      ref_forward.json      objective and its parts at x = 0 and at the stored solution
      ref_gradient.npz      the Gauss-Newton gradient at the stored solution, directional values
      ref_solution.json     the stored estimates, errors and chi2 (from gt_run.json) next to the recomputed ones
      reference_index.json  keys, meaning, units
  inputs_sha256.json        sha256 of every file in inputs/
  dump_report.json          known answers of this script and timings

Known answers of this script (written before the first run, 2026-12-09; none is a hand-set line against a model number):
  KD1  the pass-1 solve reproduces the "pass_1" estimates stored in gt_run.json: the 48 functionals within 1e-3 of the
       posterior errors (sums on the GPU are not bit reproducible), and the number of pairs whose row changed before pass 2
       equals the stored numbers;
  KD2  at the stored solution, with the rows of pass 2, the chi2 of every block and kind equals gt_run.json's within
       1e-6 relative, and the prior term within 1e-8 relative;
  KD3  the prior matrix written as a sum of its parts equals the matrix the solve uses, largest difference 0;
  KD4  the sparse prior matrix reloaded from prior.npz gives x'Px of the stored solution equal to the dense one to 1e-12 relative.

usage:  python -B dump_inputs.py [--smoke] [--cpu] [--out DIR]
        --smoke   the small pools (NC_SMOKE=1), compared with gt_run_smoke.json / gt_fields_smoke.npz, written to <out>/smoke
        --cpu     CUDA_VISIBLE_DEVICES=-1 (the smoke runs in minutes; the full run does not)
Size of the full dump: about 3.4 GB of inputs (2 x 18 float64 arrays of about 10.6 million pairs + small ones).
"""
import hashlib
import json
import os
import sys
import time

SMOKE = "--smoke" in sys.argv
if SMOKE:
    os.environ["NC_SMOKE"] = "1"
if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("ND_STAGE", "none")

import numpy as np  # noqa: E402
import torch  # noqa: E402

if "--cpu" in sys.argv:
    # the existing modules write DEV = torch.device("cuda") at import; under --cpu every such request is answered with the CPU
    # (no existing file is changed).  isinstance(x, torch.device) keeps working through the metaclass.
    _real_device = torch.device

    class _DevMeta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, _real_device)

    class _Device(metaclass=_DevMeta):
        def __new__(cls, *a, **k):
            if a and isinstance(a[0], str) and a[0].startswith("cuda"):
                a = ("cpu",) + tuple(a[1:])
            return _real_device(*a, **k)

    torch.device = _Device

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
SPD = os.path.join(PROBES, "2026-12-04_scale_prior")
sys.path.insert(0, GT)
sys.path.insert(0, SPD)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_network_step2_direction_term"))
sys.stdout.reconfigure(encoding="utf-8")
import sp_prior as SP  # noqa: E402
import nt_run as R  # noqa: E402
import gt_common as G  # noqa: E402

M, FF, ND = R.M, R.FF, R.ND
S2, NJ, CF = ND.S2, ND.NJ, ND.CF
DA = FF.DA
T64, TAG = M.T64, M.TAG
NU, NG, NEg, NPg = S2.NU, S2.NG, S2.NEg, S2.NPg
RUN = "main_n2.0"
WI, KSS = 2, 1.75
ARG = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
OUT = ARG("--out", "D:/otus_program_data/fgrev1_kit")
if SMOKE:
    OUT = os.path.join(OUT, "smoke")
IND, REF = os.path.join(OUT, "inputs"), os.path.join(OUT, "reference")
cpu = lambda t: t.detach().cpu().numpy()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def pair_arrays(res, ch, w_cache, out_dir):
    """The per-pair inputs of one chain (the chain's own numbers; nothing recomputed)."""
    z = np.load(NJ.RES[res]["cache"])
    os.makedirs(out_dir, exist_ok=True)
    sv = lambda name, a: np.save(os.path.join(out_dir, name + ".npy"), np.ascontiguousarray(a))
    for s in "pn":
        for k in ("r", "c", "gpt", "ptd", "er", "pg"):
            sv("%s_%s" % (k, s), np.asarray(z["%s_%s" % (k, s)], dtype=np.float64))
        sv("grp_" + s, np.asarray(z["grp_" + s]).astype(np.int8))
        sv("cell_" + s, cpu(getattr(ch, "cell_" + s)).astype(np.int16))
        sv("lever_cm_" + s, ch.lever_np[s])
    sv("cdphi", np.asarray(z["cdphi"], dtype=np.float64))
    sv("iep", cpu(ch.iep).astype(np.int8))
    sv("ien", cpu(ch.ien).astype(np.int8))
    sv("f_pair", ch.split_np)
    sv("w", cpu(ch.w))                       # the weight the block sees: cache weight x (pass probability | eps)
    sv("w_cache", w_cache)
    return {k: np.asarray(z["par_" + k], dtype=np.float64) for k in ("a", "d", "kappa", "eps")}


def prior_parts(ell):
    """The prior matrix as a sum of its named parts (numpy), and the total the solve uses."""
    Pb, Ps = CF.priors(ell)
    parts = {}
    P0 = np.zeros((NU, NU))
    P0[:2 * NG, :2 * NG] = Pb
    parts["bin_averages_EO"] = P0
    P1 = np.zeros((NU, NU))
    P1[:2 * NG, :2 * NG] = Ps
    parts["smoothness_EO"] = P1
    KL = np.zeros((NU, NU))
    for name in ("K", "L"):
        off, sig = S2.OFF[name], S2.PRI[name]
        for be in range(8):
            cells = off + np.arange(be * 6, be * 6 + 6)
            KL[np.ix_(cells, cells)] += (1.0 / 6.0) ** 2 / sig ** 2
        wgt = 1.0 / (sig * 0.1 / (0.6 * ell)) ** 2
        a, b = off + np.arange(1, NEg), off + np.arange(0, NEg - 1)
        for i, j, v in ((a, a, wgt), (b, b, wgt), (a, b, -wgt), (b, a, -wgt)):
            np.add.at(KL, (i, j), v)
    parts["levels_and_steps_KL"] = KL
    V, U = SP.row_means()
    D = V[1:] - V[:-1]
    l0, t0 = SP.old_widths(ell)
    s_level, s_step = SP.rule_widths(ell)
    dl = np.zeros((NU, NU))
    dl[:NG, :NG] = (1.0 / s_level ** 2 - 1.0 / l0 ** 2) * (U.T @ U) + (1.0 / s_step ** 2 - 1.0 / t0 ** 2) * (D.T @ D)
    parts["wide_scale_change_E"] = dl
    return parts


def gn_terms(blocks, data, x, P):
    """g (= minus half the gradient of the objective in the Gauss-Newton convention of ns_step2.solve) and H, at x."""
    H = P.clone()
    g = -(P @ x)
    for B, d in zip(blocks, data):
        st, Jr, Jm, Jv = B.stats_and_jac(x)
        Jw, rw = B.white(Jr, d["w_r"]), B.white(d["y_r"] - st["mean"], d["w_r"])
        H += Jw.T @ Jw
        g += Jw.T @ rw
        del Jr, Jw
        for J, y, f, w in ((Jm, d["y_mu"], st["mu"], d["w_mu"]), (Jv, d["y_v"], st["v"], d["w_v"])):
            Js = J * torch.sqrt(w)[:, None]
            H += Js.T @ Js
            g += Js.T @ ((y - f) * torch.sqrt(w))
        del Jm, Jv
    return g, H


def block_arrays(B, d, tag, x_ref):
    """Reference arrays of one block at x = 0 and at the stored solution (prefix tag)."""
    o = {}
    o[tag + "bins"], o[tag + "group_of_row"], o[tag + "gkey"] = B.bins, B.g_np, B.gkey
    o[tag + "dil_r"], o[tag + "fg"] = cpu(B.dil_r), np.asarray(B.fg)
    o[tag + "var_m_ref"] = cpu(B.var_m_ref)
    o[tag + "y_r"], o[tag + "w_r"] = cpu(d["y_r"]), cpu(d["w_r"])
    for k in ("y_mu", "w_mu", "y_v", "w_v"):
        o[tag + k] = cpu(d[k])
    o[tag + "ok"], o[tag + "S0_data"] = np.asarray(d["ok"]), np.asarray(d["S0"])
    o[tag + "glo"], o[tag + "ghi"], o[tag + "gtau"] = cpu(B.glo), cpu(B.ghi), cpu(B.gtau)
    o[tag + "cH"], o[tag + "cL"] = B.cH_np, B.cL_np
    o[tag + "d_os"], o[tag + "d_ss"], o[tag + "d_band"] = B.d_os[WI], B.d_ss[WI], B.d_band     # group sums of the data, window WI
    o[tag + "d_os_w0"], o[tag + "d_ss_w0"] = B.d_os[0], B.d_ss[0]
    st_l = B.stats("layer")
    o[tag + "neff_layer"] = cpu(st_l["neff"])
    o[tag + "mean_layer"] = cpu(st_l["mean"])
    s0d, mean_d, var_d = ND.C.data_rows(B.dfold.sum(axis=0))
    o[tag + "s0d_all"], o[tag + "mean_d_all"], o[tag + "var_d_all"] = s0d, mean_d, var_d
    R0 = B.sums(None)[0]
    o[tag + "neff0_all"] = cpu(R0[0] ** 2 / torch.clamp(R0[2], min=1e-300))
    for name, x in (("zero", None), ("stored", x_ref)):
        st = B.stats(x)
        for k in ("mean", "mu", "v", "S0", "neff"):
            o["%s%s_%s" % (tag, k, name)] = cpu(st[k])
        o["%sGs_%s" % (tag, name)], o["%sBn_%s" % (tag, name)] = cpu(st["Gs"]), cpu(st["Bn"])
    return o


def main():
    t0 = time.time()
    log = lambda s: print("%s (%.0f s)" % (s, time.time() - t0), flush=True)
    os.makedirs(IND, exist_ok=True)
    os.makedirs(REF, exist_ok=True)
    rec = json.load(open(os.path.join(GT, "gt_run%s.json" % TAG), encoding="utf-8"))
    stored = rec["runs"][RUN]
    x_ref = np.load(os.path.join(GT, "gt_fields%s.npz" % TAG))["main_n2p0"]
    report = {"smoke": SMOKE, "device": str(T64(np.zeros(1)).device), "known_answers": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    k = DA.model_kinematics(NJ.RES["Z"]["cache"])
    pw = G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"])
    zc, jc = np.load(NJ.RES["Z"]["cache"])["w"], np.load(NJ.RES["J"]["cache"])["w"]
    chz.w = chz.w * T64(pw)
    SP.install("wide")
    log("chains built: Z %d pairs, J %d pairs" % (chz.n, chj.n))
    # ---- per pair inputs
    par = {"Z": pair_arrays("Z", chz, zc, os.path.join(IND, "Z")), "J": pair_arrays("J", chj, jc, os.path.join(IND, "J"))}
    log("per-pair arrays written")
    # ---- the prior
    ell = ND.ELL
    parts = prior_parts(ell)
    P_total = SP.matrix(ell, *SP.rule_widths(ell))
    diff = float(np.abs(sum(parts.values()) - P_total).max())
    report["known_answers"]["KD3"] = {"largest_difference": diff, "pass": bool(diff == 0.0)}
    sp = {}
    for name, A in list(parts.items()) + [("total", P_total)]:
        i, j = np.nonzero(A)
        sp["%s_i" % name], sp["%s_j" % name], sp["%s_v" % name] = i.astype(np.int32), j.astype(np.int32), A[i, j]
    sp["n"], sp["ell"] = np.array(NU), np.array(ell)
    sp["symmetry_error"] = np.array(float(np.abs(P_total - P_total.T).max()))
    np.savez(os.path.join(IND, "prior.npz"), **sp)
    i, j = sp["total_i"], sp["total_j"]
    import scipy.sparse as ssp
    Ps_ = ssp.coo_matrix((sp["total_v"], (i, j)), shape=(NU, NU)).tocsr()
    q_sparse, q_dense = float(x_ref @ (Ps_ @ x_ref)), float(x_ref @ (P_total @ x_ref))
    report["known_answers"]["KD4"] = {"sparse": q_sparse, "dense": q_dense, "relative_difference": abs(q_sparse - q_dense) / abs(q_dense), "pass": bool(abs(q_sparse - q_dense) / abs(q_dense) < 1e-12)}
    del parts
    A = cpu(S2.functionals())
    np.save(os.path.join(IND, "functionals_A.npy"), A)
    np.save(os.path.join(IND, "scale.npy"), cpu(S2.SCALE))
    np.save(os.path.join(IND, "x_stored.npy"), x_ref)
    log("prior (nnz %d) and functionals written" % i.size)
    # ---- pass 1
    for ch in chains:
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    bin1 = [cpu(ch.bin).astype(np.int16) for ch in chains]

    def make_blocks():
        blocks = [ND.BlockD("Z", chain=chz, var="_glob"), ND.BlockD("J", chain=chj, var="_rule")]
        data = [blocks[0].data(WI, kss=KSS), blocks[1].data(WI)]
        return blocks, data

    blocks, data = make_blocks()
    xa, sa = ND.run(blocks, data, "pass 1", log, iters=R.ITERS)
    xa_np = cpu(xa)
    d1 = float(np.max(np.abs(np.array(sa["est"]) - np.array(stored["pass_1"]["est"])) / np.array(stored["sd"])))
    moved = [ch.point(xa) for ch in chains]
    report["known_answers"]["KD1"] = {"largest_difference_in_posterior_errors": d1, "pairs_whose_row_changed": moved, "stored": stored["pass_1"]["pairs_whose_row_changed_before_pass_2"],
                                      "pass": bool(d1 < 1e-3 and moved == stored["pass_1"]["pairs_whose_row_changed_before_pass_2"])}
    log("KD1: pass 1 against the stored pass 1: %.2e posterior errors, rows changed %s (stored %s)" % (d1, moved, stored["pass_1"]["pairs_whose_row_changed_before_pass_2"]))
    np.save(os.path.join(IND, "x_pass1.npy"), xa_np)
    del blocks, data, xa, sa
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    bin2 = [cpu(ch.bin).astype(np.int16) for ch in chains]
    np.savez(os.path.join(REF, "ref_pairs.npz"), Z_bin_pass1=bin1[0], Z_bin_pass2=bin2[0], J_bin_pass1=bin1[1], J_bin_pass2=bin2[1])
    # ---- pass-2 blocks: forward products at x = 0 and at the stored solution, the gradient and the errors
    blocks, data = make_blocks()
    x = T64(x_ref)
    Pt = T64(P_total)
    zero = [B.chi2(B.stats(None), d) for B, d in zip(blocks, data)]
    parts_x = [B.chi2(B.stats(x), d) for B, d in zip(blocks, data)]
    prior_term = float(x @ (Pt @ x))
    fwd = {"chi2_parts_zero": zero, "prior_zero": 0.0, "chi2_parts_stored": parts_x, "prior_stored": prior_term,
           "objective_zero": float(sum(sum(p) for p in zero)), "objective_stored": float(sum(sum(p) for p in parts_x) + prior_term),
           "rows": [{"phi_rows": B.nrow, "groups": B.G, "group_rows_used": int(d["ok"].sum())} for B, d in zip(blocks, data)],
           "order": "[block Z, block J][phi rows, group means, group variances]"}
    json.dump(fwd, open(os.path.join(REF, "ref_forward.json"), "w", encoding="utf-8"), indent=1)
    cmp = lambda a, b: max(abs(u - v) / max(abs(v), 1e-300) for aa, bb in zip(a, b) for u, v in zip(aa, bb))
    r2 = cmp(parts_x, stored["chi2"])
    rz = cmp(zero, stored["chi2_zero_fields"])
    rp = abs(prior_term - stored["prior_term"]) / stored["prior_term"]
    report["known_answers"]["KD2"] = {"largest_relative_difference_of_chi2_at_stored_solution": r2, "at_zero": rz, "prior_term_relative_difference": rp,
                                      "pass": bool(r2 < 1e-6 and rp < 1e-8)}
    log("KD2: chi2 at the stored solution against gt_run.json: %.2e (zero %.2e), prior term %.2e" % (r2, rz, rp))
    arrays = {}
    for B, d, tag in zip(blocks, data, ("Z_", "J_")):
        arrays.update(block_arrays(B, d, tag, x))
    np.savez(os.path.join(REF, "ref_blocks.npz"), **arrays)
    g, H = gn_terms(blocks, data, x, Pt)
    At = T64(A)
    C = At @ torch.linalg.solve(H, At.T)
    sd_ref = cpu(torch.sqrt(torch.diagonal(C)))
    est_ref = A @ x_ref
    rng = np.random.default_rng(20261209)
    scale = cpu(S2.SCALE)
    dirs = rng.standard_normal((5, NU)) * scale[None, :]                  # five fixed directions, in units of the stop-rule scale
    np.save(os.path.join(IND, "fd_directions.npy"), dirs)
    gn = cpu(g)
    # directional derivative of the objective in the Gauss-Newton convention: -2 g.u ; finite differences of the exact objective: (f(x+hu) - f(x-hu)) / 2h
    h = 1e-5   # the exact objective has jumps of ~3e-3 per pair crossing a hard side-band edge (J, nd_step2.py:268-269): h must be small
    fd = []
    for u in dirs:
        ut = T64(u)
        f = []
        for sgn in (1.0, -1.0):
            xx = x + sgn * h * ut
            f.append(sum(sum(B.chi2(B.stats(xx), d)) for B, d in zip(blocks, data)) + float(xx @ (Pt @ xx)))
        fd.append((f[0] - f[1]) / (2.0 * h))
    np.savez(os.path.join(REF, "ref_gradient.npz"), g_gn=gn, directional_gn=-2.0 * (dirs @ gn), directional_fd=np.array(fd), fd_step=np.array(h), sd48=sd_ref, est48=est_ref)
    # one iterated class: a single Gauss-Newton step (no halving) from x_pass1 with the pass-2 rows frozen
    x1 = T64(np.load(os.path.join(IND, "x_pass1.npy")))
    g1, H1 = gn_terms(blocks, data, x1, Pt)
    step = cpu(torch.linalg.solve(H1, g1))
    sd1 = cpu(torch.sqrt(torch.diagonal(At @ torch.linalg.solve(H1, At.T))))
    np.savez(os.path.join(REF, "ref_step.npz"), step=step, step48=A @ step, step48_in_sd=(A @ step) / sd1, sd48_at_pass1=sd1, x_after=cpu(x1) + step)
    json.dump({"stored": {"est": stored["est"], "sd": stored["sd"], "chi2": stored["chi2"], "prior_term": stored["prior_term"], "iterations": stored["iterations"],
                          "rows": stored["rows"], "pass_1": stored["pass_1"], "config": stored["config"]},
               "recomputed_at_stored_solution": {"est": est_ref.tolist(), "sd": sd_ref.tolist(), "chi2": parts_x, "prior_term": prior_term,
                                                 "largest_difference_est_in_stored_sd": float(np.max(np.abs(est_ref - np.array(stored["est"])) / np.array(stored["sd"]))),
                                                 "largest_relative_difference_sd": float(np.max(np.abs(sd_ref / np.array(stored["sd"]) - 1.0)))}},
              open(os.path.join(REF, "ref_solution.json"), "w", encoding="utf-8"), indent=1)
    log("gradient: max |g| / scale-weighted %.3e ; directional gn vs fd: %s" % (float(np.max(np.abs(gn))), " ".join("%.4e/%.4e" % (a, b) for a, b in zip(-2.0 * (dirs @ gn), fd))))
    # ---- config, index, hashes, report
    cfg = {"run": RUN, "window_index": WI, "window_name": ND.WNAME[WI], "same_sign_factor_Z": KSS, "ell": ell, "NE_coarse_eta": ND.NE, "NP_phi": ND.NP, "NBIN": ND.NBIN, "NKEY": ND.NKEY,
           "NU": NU, "NG": NG, "offsets": S2.OFF, "priors_K_L": S2.PRI, "edge_over_half_width": ND.EDGE, "band_J": list(ND.BAND_J), "min_s0": ND.MIN_S0,
           "m_mu": ND.C.M_MU, "KB_GeV_per_cm": FF.KB, "iteration_cap": R.ITERS, "tol": 1e-3, "n_halvings": 5,
           "blocks": {r: {k: NJ.RES[r][k] for k in ("m0", "lo", "hi", "tau")} for r in ("Z", "J")},
           "layer_parameters_by_group": {r: {k: v.tolist() for k, v in par[r].items()} for r in par},
           "pairs": {"Z": int(chz.n), "J": int(chj.n)}, "functional_names": SP.NAMES, "stored_run": {"iterations": stored["iterations"], "reached_the_stop_line": stored["reached_the_stop_line"]}}
    json.dump(cfg, open(os.path.join(IND, "config.json"), "w", encoding="utf-8"), indent=1)
    for res, B in zip(("Z", "J"), blocks):
        v = "_glob" if res == "Z" else "_rule"
        z = np.load(os.path.join(ND.HERE, "nd_data_%s%s.npz" % (res, v)))
        hw = np.load(os.path.join(ND.HERE, "nd_windows.npz"))["hw_" + res]
        dd = {"os": z["os"].sum(axis=0), "hw": hw}
        dd["ss" if res == "Z" else "band"] = z["ss" if res == "Z" else "band"].sum(axis=0)
        np.savez(os.path.join(IND, "%s_data.npz" % res), **dd)
    report["input_files"] = {}
    for root, _, files in os.walk(IND):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            report["input_files"][os.path.relpath(p, OUT).replace("\\", "/")] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    json.dump(report["input_files"], open(os.path.join(OUT, "inputs_sha256.json"), "w", encoding="utf-8"), indent=1)
    index = {}
    for fn in ("ref_pairs.npz", "ref_blocks.npz", "ref_gradient.npz", "ref_step.npz"):
        z = np.load(os.path.join(REF, fn))
        index[fn] = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}
    json.dump(index, open(os.path.join(REF, "reference_index.json"), "w", encoding="utf-8"), indent=1)
    report["total_input_bytes"] = int(sum(v["bytes"] for v in report["input_files"].values()))
    report["wall_s"] = time.time() - t0
    json.dump(report, open(os.path.join(OUT, "dump_report.json"), "w", encoding="utf-8"), indent=1)
    log("done; known answers: " + json.dumps({k: v["pass"] for k, v in report["known_answers"].items()}))


if __name__ == "__main__":
    main()
