# -*- coding: utf-8 -*-
"""The data-stage joint fit, version 4: version 3 with the layer and the two model tables taken from folders
that the caller names (probe).

Label: probe; my implementation (Fable), no second implementation.
Version 3 (probes/2026-12-03_fit_v2/fitv3.py) is imported and nothing of its likelihood is changed.  Three things
it read from fixed places are now read from configured ones:

  the layer      bg_fitlayer_arrays.npz, bg_fitlayer.json (control and window bins, the layer's own fit) and
                 cache.npz (the data's window sums: count, mean, variance, charge, charge variance)
  the J/psi model  jtc_table.json (base and derivatives at theta_ref), jtc_extras.json (sampling errors, even/odd)
  the Z model      zt_theta0.json, zt_ktheta.json, zt_extras.json

configure(layer, jdir, zdir) must be called before the first context; it also takes the expansion point from the
tables (both must have the same).  One configuration per process: the wrapped
libraries keep module-level state.  kcharge.measured is replaced by a copy that reads the configured cache (the
original has the old cache's path written in).
Not changed, and said so: the J/psi weight-choice term W2 - W1 of the rows' errors stays the theta = 0 difference of
the tables of 2026-12-03 (modelcov.W1, W2 are read at import), as in version 3.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_fit_v2"))
import fitv3 as F3  # noqa: E402

F = F3.F
THETA_REF = F3.THETA_REF
PRIOR, NAMES, KF, KB, RES, JR, MC, R, KC, K1 = F3.PRIOR, F3.NAMES, F3.KF, F3.KB, F3.RES, F3.JR, F3.MC, F3.R, F3.KC, F3.K1
fit, new_context, freeze, residuals, jacobian, blocks = F3.fit, F3.new_context, F3.freeze, F3.residuals, F3.jacobian, F3.blocks
OLD_LAYER = os.path.join(PROBES, "2026-11-29_background_layer")
OLD_TABLES = F3.TDIR
CFG = {"layer": OLD_LAYER, "jdir": OLD_TABLES, "zdir": OLD_TABLES, "configured": False}


def configure(layer=OLD_LAYER, jdir=OLD_TABLES, zdir=OLD_TABLES):
    global THETA_REF
    import bg_fitlayer as BF
    assert not CFG["configured"], "one configuration per process"
    BF.OUTN, BF.OUTJ = os.path.join(layer, "bg_fitlayer_arrays.npz"), os.path.join(layer, "bg_fitlayer.json")
    KF.LAYER = layer
    JR.TABLE = os.path.join(jdir, "jtc_table.json")
    MC.EXTRA = json.load(open(os.path.join(jdir, "jtc_extras.json"), encoding="utf-8"))
    R.ZDIR = zdir
    R.ZEX = json.load(open(os.path.join(zdir, "zt_extras.json"), encoding="utf-8"))
    # the expansion point is the tables' own; the two tables must agree.  Version 3's wrappers read the module
    # global fitv3.THETA_REF when they are called, so setting it moves the whole model (added 2026-12-04 for the
    # tables re-expanded at the new solution).
    refs = [np.array(json.load(open(path, encoding="utf-8"))["theta_ref"], float) for path in (JR.TABLE, os.path.join(zdir, "zt_theta0.json"))]
    assert np.allclose(refs[0], refs[1], rtol=0, atol=1e-15), "the two tables' expansion points differ"
    F3.THETA_REF = THETA_REF = refs[0]
    CFG.update({"layer": layer, "jdir": jdir, "zdir": zdir, "configured": True})


def install_quadratic(path):
    """The model gets, on top of the linear tables, 1/2 v^T H v with v = (c_g0, s_g0, c_g1, s_g1) per cell and per
    number (share, mean, variance, charge); H from tp_build.py (TP_WHAT=quad).  Added 2026-12-04: the statistics
    are summed over phi, the four are first harmonics in phi, so the response to them is of second order and a
    tangent is not the model.  The tables must be expanded at a point with c = s = 0, where their own c, s
    derivatives are the true first-order terms.  Call after configure().  The fit's Jacobian is numerical
    (central differences of the residuals), so nothing else has to know."""
    Q = json.load(open(path, encoding="utf-8"))
    idx = list(Q["index"])
    assert CFG["configured"] and "quadratic" not in CFG
    assert np.allclose(np.array(Q["theta_ref"], float), F3.THETA_REF, rtol=0, atol=1e-15), "the form belongs to another expansion point"
    assert all(F3.THETA_REF[k] == 0.0 for k in idx), "the tables must be expanded at c = s = 0"
    QS = ("fw", "mean", "var", "charge")
    Hs = {res: {int(c): {q: np.array(row[q]["H"], float) for q in QS} for c, row in Q[key].items()} for res, key in ((RES[0], "Z"), (RES[1], "J"))}
    # the first-order term of the four from the stencil (step 5e-3) in place of the tables' (step 1 percent of the
    # prior, dominated by single pairs crossing the window edges): the difference of the two is added
    Gs = {res: {int(c): {q: np.array(row[q]["g_stencil"], float) - np.array(row[q]["d_table"], float) for q in QS} for c, row in Q[key].items()}
          for res, key in ((RES[0], "Z"), (RES[1], "J"))}
    mm = KF.model_moments

    def with_form(theta, res, base, der, S):
        fw, mean, var, chg, m = mm(theta, res, base, der, S)
        v = np.asarray(theta, float)[idx]
        for c in KF.CELLS[res]:
            H, G = Hs[res][c], Gs[res][c]
            fw[c] = fw[c] + float(G["fw"] @ v) + 0.5 * float(v @ H["fw"] @ v)
            mean[c] = mean[c] + float(G["mean"] @ v) + 0.5 * float(v @ H["mean"] @ v)
            var[c] = var[c] + float(G["var"] @ v) + 0.5 * float(v @ H["var"] @ v)
            chg[c] = chg[c] + float(G["charge"] @ v) + 0.5 * float(v @ H["charge"] @ v)
        return fw, mean, var, chg, m

    KF.model_moments = with_form
    # the rows' errors carry "noise of the tables' derivative times (theta - theta_ref)^2" (deviation D3).  For the
    # four that noise belongs to the tables' small-step derivative, which the form no longer uses; the stencil's
    # step is 60 to 250 times larger and its noise variance smaller by that factor.  The term of the four is dropped.
    mc, zc = MC.model_cov, R.z_cov

    def without_the_four(theta):
        t = np.array(theta, float).copy()
        t[idx] = F3.THETA_REF[idx]
        return t

    MC.model_cov = lambda c, theta, parts: mc(c, without_the_four(theta), parts)
    R.z_cov = lambda c, theta: zc(c, without_the_four(theta))
    CFG["quadratic"] = path


def hold_cs():
    """The model evaluated with c, s at the expansion point, whatever the fit's c, s: the model's four numbers and
    the two model covariances of the rows' errors.  Same three wrappers as kbase4.py's hold_cs (control TP_HOLD_CS);
    moved here 2026-12-04 so that configure_from gives back the fit that a stored file holds.  Call after
    configure() and after install_quadratic() if there is one."""
    assert CFG["configured"] and not CFG.get("held")
    mm, mc, zc = KF.model_moments, MC.model_cov, R.z_cov
    four = [2, 3, 8, 9]

    def held(theta):
        t = np.array(theta, float).copy()
        t[four] = F3.THETA_REF[four]
        return t

    KF.model_moments = lambda theta, *a, **k: mm(held(theta), *a, **k)
    MC.model_cov = lambda c, theta, parts: mc(c, held(theta), parts)
    R.z_cov = lambda c, theta: zc(c, held(theta))
    CFG["held"] = True


def install_z_control_shares(path):
    """The Z block's model shares in the control bins (rec['fc']) taken from an npz with 'cells' and 'fc'
    (cells x 30 control bins: the model's share of each bin in its total over 60-120 GeV).
    Added 2026-12-04 (probes/2026-12-04_remaining_nonclosure/rn_fc_parity.py): the layer took these shares from the
    pool WITHOUT weights at theta = 0 (2026-11-29), while the fit's model is the pool with the weights A x T x U; the
    layer's low band 60-76 GeV is higher by 2.4 % to 18.7 %.  With the weighted model's shares the fit with
    c = s = 0 drops by 28.75 in chi2 with no new parameter.  The J/psi layer was rebuilt with the fit's model and
    agrees to 0.1 %; it is not touched.  Call after configure()."""
    assert CFG["configured"] and "z_control_shares" not in CFG
    z = np.load(path)
    cells, fc = [int(c) for c in z["cells"]], np.asarray(z["fc"], float)
    la = KF.layer_arrays

    def with_shares(*a, **k):
        out = la(*a, **k)
        for rec in out[RES[0]]:
            new = fc[cells.index(int(rec["cell"]))]
            assert new.shape == np.shape(rec["fc"])
            rec["fc"] = new.copy()
        return out

    KF.layer_arrays = with_shares
    CFG["z_control_shares"] = path


def configure_from(path):
    """Configure as the fit stored in a kbase4_*.json was (its "configuration"); returns that json.
    Until 2026-12-04 the stored flag "c_s_held_at_the_expansion_point" was not applied here: a caller configuring
    from kbase4_Vzh.json or kbase4_Vfh.json got the tangent model, not the stored fit.  It is applied now."""
    blob = json.load(open(path, encoding="utf-8"))
    c = blob["configuration"]
    configure(c["layer"], c["J_table"], c["Z_table"])
    if c.get("quadratic"):
        install_quadratic(c["quadratic"])
    if c.get("z_control_shares"):
        install_z_control_shares(c["z_control_shares"])
    if blob.get("c_s_held_at_the_expansion_point"):
        hold_cs()
    if blob.get("solver") == "lm":
        # the stored fit was made with the damped solver (tp_lm.py); the plain Gauss-Newton of kbase.gn ends at its
        # cap of 40 iterations on the quadratic-form model (found 2026-12-04: the first stored Vq had iters [40, 40])
        import tp_lm
        tp_lm.install()
        CFG["solver"] = "lm"
    return blob


def measured(ctx, x):
    """kcharge.measured, copied; the only change is the cache it reads (CFG['layer'])."""
    L = KF.L
    cache = np.load(os.path.join(CFG["layer"], "cache.npz"))
    out = {}
    for res in RES:
        b = ctx[res]
        theta, Lr, per = KF.unpack(KB.block_par(x, res), res)
        fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
        osr = cache["os_" + ("Z" if res == RES[0] else "J")]
        out[res] = []
        for k, c in enumerate(KF.CELLS[res]):
            rec, dat = b["recs"][k], b["data"][c]
            cnt, qv, qv2 = osr[k][0], osr[k][5], osr[k][6]
            nw = len(rec["xw"])
            hit = [i for i in range(cnt.size - nw + 1) if abs(cnt[i:i + nw].sum() - dat["n_tot"]) < 0.5]
            assert len(hit) == 1, (res, c, hit)
            i = hit[0]
            n = float(cnt[i:i + nw].sum())
            q1, q2d = float(qv[i:i + nw].sum() / n), float(qv2[i:i + nw].sum() / n)
            N_m, N_c, k0, k1 = per[c]
            args = (rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1, KF.MRES[res])
            a = L.mixture_moments(*args, 0.0)[1]
            s = L.mixture_moments(*args, 1.0)[1] - a
            q2m = (q2d - a) / s
            out[res].append({"cell": int(c), "n": n, "mean_qv": q1, "q2_data": q2d, "q2_model_var": float(q2m)})
            KC.TABLE[id(rec)] = float(q2m)
    return out


KC.measured = measured


def start(theta, z_block):
    """A starting vector: theta, the Z block as given, the J/psi block from the configured layer's own fit."""
    recs = KF.layer_arrays()[RES[1]]
    jb = np.concatenate([[r["fit"]["N_m"], r["fit"]["N_c"], r["fit"]["k0"], r["fit"]["k1"]] for r in recs])
    return np.concatenate([np.asarray(theta, float), np.asarray(z_block, float), jb])
