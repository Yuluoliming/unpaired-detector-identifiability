# -*- coding: utf-8 -*-
"""Step two on data under the settled rule, with the model's counterpart of the drop (probe; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Why.  Ziqing 2026-12-03: for the J/psi and the psi(2S), move each muon's phi to the decay point and drop the pairs
that cannot be moved.  ds_rule.py: "cannot be moved" = a muon has no global track.  ds_data.py: the J/psi data sums
under the rule (variant "_rule").  ds_pass.py: the probability eps that a pair of given kinematics is kept, measured
on data, as a function of (D, 1/pT+, 1/pT-, eta+, eta-).  The model's pairs have no such loss; this script gives them
the weight eps and reruns step two (Z rows + J/psi rows; solver, windows, priors, background treatment of nd_step2.py).

How eps is applied to the model (technical choices, with the reason):
    kinematics  the generated pT (after radiation), eta and phi of each muon, not the pT after the kernel.
        R: whether a muon is left without a global track depends on where the two trajectories run in the muon
           chambers, not on the measurement error of the momentum.  A weight that depends on the smeared pT would be
           correlated with the mass error of the same pair and would move the window mean by itself.
        Control: the run "smeared" uses pT / (1 + r) of the bare kernel instead.
    when        the weight is set before the J/psi block is built, so the valid rows, the model's share of the row
                errors and the effective pairs all see it.  The weight does not depend on the unknowns.
    not done    the model's shares of the two charge orderings before the drop are 50 : 50, the data's are
                54.0 : 46.0 (peak alone, all eta, ds_data.json).  eps does not touch that.  Control: the run "share"
                multiplies each ordering by one constant so that the model's share after eps equals the data's.
Runs (window n2.0 = 2 sigma68 unless said):
    ka        data "_vtxdrop", model weight untouched                            known answer KA1
    noeps     data "_rule", model weight untouched                               the nearly parallel pairs alone
    eps       data "_rule", weight x eps (network, peak core) : n2.0 (main), n1.5, n2.5, frozen
    table     data "_rule", weight x eps (binned table, same training pairs)
    wide      data "_rule", weight x eps (network trained on the wide window: twice the background)
    smeared   data "_rule", weight x eps evaluated at the pT after the bare kernel
    share     data "_rule", weight x eps x one constant per ordering

Known answers (written before the run):
  KA1  run "ka" reproduces the stored sandbox run vtxdrop_n2.0 (../2026-12-03_network_step2_data/nd_vtx_run.json):
       the 40 estimates within 1e-4 of their posterior errors (sums on the GPU are not bit-reproducible).
  KA2  this script's feature path, fed with the data's pairs of ds_pass.py's test core, gives the mean of eps that
       ds_pass.json records for them ("mass_slices_test.core.predicted") to 1e-6.  It checks the stored network, the
       input scales and the sign of D; it does not check that the model's "p" muon is the positive one (evidence
       for that: the half-split test of 2026-12-03, charge-odd amplitude +1.1 on the J/psi rows).
Written before the run (2026-12-03; probability).  "Posterior errors" are those of the run compared against.
  PA1  (0.85)  noeps against the sandbox's vtxdrop_n2.0: all 40 estimates within 0.1 posterior errors.
  PA2  (0.60)  mean of eps over the model's pairs of the core (bare-kernel mass within 0.06 GeV of the peak): for
               D < 0 within 0.03 of the data's 0.754, for D > 0 within 0.01 of the data's 0.965 (ds_pass.json, peak
               alone, predicted).
  PA3  (0.75)  the model's share of D > 0 after eps (same pairs): between 0.54 and 0.58 (data, peak alone, kept: 0.599).
  PA4  (0.70)  eps against noeps: the scale moves by less than 0.5 posterior errors in every eta bin.
  PA5  (0.60)  eps against noeps: K averaged over the four bins with |eta| < 1.2 moves up, by 0 to 0.010.
               (the cowboys that are lost are the high-pT ones, whose mass resolution is worse; without eps the
               model's rows are too wide, and K reads low.)
  PA6  (0.60)  eps against noeps: L averaged over the eight bins moves by less than 1 MeV.
  PA7  (0.65)  the rows "mu- one phi bin below" (cowboys alone; variance data / model 0.940 in the sandbox): with
               eps the ratio moves towards 1 by 0.005 to 0.04 against noeps.
  PA8  (0.70)  the rows "mu- one phi bin above" (seagulls alone; 1.034 in the sandbox): the ratio changes by less
               than 0.01.
  PA9  (0.55)  chi2 of the J/psi group variance rows (sandbox 916.6): with eps lower than noeps by more than 100,
               and still above 400 (the width that depends on the ordering is not in the model).
  PA10 (0.65)  chi2 of the J/psi group mean rows with eps between 40 and 90 (sandbox 57.5 on 60 rows).
  PA11 (0.45)  the mean residual of the rows "one bin above" minus that of "one bin below" (sandbox +0.37 +- 0.10
               MeV) falls below 0.25 MeV in absolute value with eps.
  Controls, each against the main run (eps, n2.0):
  PA12 (0.65)  table: all 40 estimates within 0.3 posterior errors.
  PA13 (0.60)  wide: within 0.3.
  PA14 (0.60)  smeared: within 0.3, and the mean of the eight scale estimates moves by less than 3e-5.
  PA15 (0.75)  share: within 0.2.
  PA16 (0.65)  with eps the average K of the four inner bins still rises with the window: n1.5 < n2.0 < n2.5 < frozen.
usage: python -B ds_apply.py -> ds_apply.json, ds_apply_fields.npz   (NC_SMOKE=1: the small pools, wiring only)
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
STEP2 = os.path.join(PROBES, "2026-12-03_network_step2_data")
sys.path.insert(0, STEP2)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("ND_STAGE", "none")
import nd_step2 as ND  # noqa: E402
import nd_vtx_run as VR  # noqa: E402
import ds_pass as P  # noqa: E402
from dc_common import mass  # noqa: E402

DEV, F64 = ND.DEV, ND.F64
M0, CORE = 3.0969, 0.060
INNER = [2, 3, 4, 5]
wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi


def model_kinematics(path):
    """Generated kinematics of the model's pairs, in the order of ns_step2.Chain2 (stride 1)."""
    z = np.load(path)
    g = lambda k: np.asarray(z[k], dtype=np.float64)
    k = {"D": wrap(g("pg_n") - g("pg_p")), "ptp": g("gpt_p"), "ptn": g("gpt_n"), "ep": g("eg_p"), "en": g("eg_n"), "rp": g("r_p"), "rn": g("r_n")}
    k["m_gen"] = mass(k["ptp"], k["ep"], g("pg_p"), k["ptn"], k["en"], g("pg_n"))
    return k


def eps_net(net, scales, D, ptp, ptn, ep, en):
    return P.predict(net, P.features(D, ptp, ptn, ep, en, scales))


def bare_mass(ch):
    out = []
    with torch.no_grad():
        for a in range(0, ch.n, ND.CHUNK):
            out.append(ch.mass(None, slice(a, min(a + ND.CHUNK, ch.n))).cpu().numpy())
    return np.concatenate(out)


def model_summary(w0, eps, k, core, sup):
    """Readings of one weight on the model's side (pairs of the core by the bare-kernel mass)."""
    w, pos = w0 * core, k["D"] > 0
    f = lambda sel: float((w * eps * sel).sum() / (w * sel).sum())
    return {"mean_eps": f(np.ones(w.size)), "mean_eps_D_negative": f(~pos), "mean_eps_D_positive": f(pos),
            "share_D_positive_before": float((w * pos).sum() / w.sum()), "share_D_positive_after": float((w * eps * pos).sum() / (w * eps).sum()),
            "weight_outside_the_table_support": float((w * eps * ~sup).sum() / (w * eps).sum()),
            "effective_pairs_before": float(w0.sum() ** 2 / (w0 ** 2).sum()), "effective_pairs_after": float((w0 * eps).sum() ** 2 / ((w0 * eps) ** 2).sum())}


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    smoke = ND.SMOKE
    tag_out = "_smoke" if smoke else ""
    out = {"label": "probe, sandbox; data readings are not results", "smoke": smoke, "runs": {}, "classes": {}, "model": {}}
    # ---- the maps and the model's kinematics
    net, sc = P.load_net(os.path.join(HERE, "ds_pass_net.pt"))
    netw, scw = P.load_net(os.path.join(HERE, "ds_pass_net_wide.pt"))
    T = dict(np.load(os.path.join(HERE, "ds_pass_binned.npz")))
    rec = json.load(open(os.path.join(HERE, "ds_pass.json"), encoding="utf-8"))
    dsd = json.load(open(os.path.join(HERE, "ds_data.json"), encoding="utf-8"))
    # KA2: the feature path on the data's test core
    raw = P.O.load("charm")
    cj = P.O.RES["J/psi"]
    J = P.pairs(raw, cj, cj["read"][0], cj["read"][1])
    tc = (J["entry"] % 2 == 1) & (np.abs(J["m"] - cj["m0"]) < P.CORE)
    got = float(eps_net(net, sc, J["D"][tc], J["ptp"][tc], J["ptn"][tc], J["ep"][tc], J["en"][tc]).mean())
    want = rec["mass_slices_test"]["core"]["predicted"]
    out["KA2"] = {"mean_eps_here": got, "recorded": want, "abs_difference": abs(got - want), "pass": bool(abs(got - want) < 1e-6)}
    log("KA2: mean of eps on the data's test core, this path %.7f, recorded %.7f -> %s" % (got, want, out["KA2"]["pass"]))
    del raw, J
    chain = ND.S2.Chain2(ND.NJ.RES["J"]["cache"])
    k = model_kinematics(ND.NJ.RES["J"]["cache"])
    assert k["D"].size == chain.n
    w0_t = chain.w.clone()
    w0 = w0_t.cpu().numpy()
    mb = bare_mass(chain)
    core = (np.abs(mb - M0) < CORE).astype(np.float64)
    e_tab, sup = P.binned_predict(T, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"])
    E = {"eps": eps_net(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"]), "table": e_tab,
         "wide": eps_net(netw, scw, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"]),
         "smeared": eps_net(net, sc, k["D"], k["ptp"] / (1.0 + k["rp"]), k["ptn"] / (1.0 + k["rn"]), k["ep"], k["en"])}
    pos = k["D"] > 0
    f_d = dsd["peak_alone"]["all_eta"]["share_D_positive_kept"]
    f_m = float((w0 * core * E["eps"] * pos).sum() / (w0 * core * E["eps"]).sum())
    E["share"] = E["eps"] * np.where(pos, f_d / f_m, (1.0 - f_d) / (1.0 - f_m))
    for name, e in E.items():
        out["model"][name] = model_summary(w0, e, k, core, sup)
        m = out["model"][name]
        log("model, %-8s: mean eps %.4f (D < 0 %.4f, D > 0 %.4f) ; share of D > 0 %.4f -> %.4f ; weight outside the table's support %.4f ; effective pairs %.3g -> %.3g"
            % (name, m["mean_eps"], m["mean_eps_D_negative"], m["mean_eps_D_positive"], m["share_D_positive_before"], m["share_D_positive_after"], m["weight_outside_the_table_support"],
               m["effective_pairs_before"], m["effective_pairs_after"]))
    wc = w0 * core
    out["model"]["generated_mass_outside_the_training_core"] = float((w0 * (np.abs(k["m_gen"] - M0) >= CORE) * core).sum() / wc.sum())
    out["model"]["data_share_D_positive_kept"] = f_d
    out["model"]["constants_of_the_share_run"] = [f_d / f_m, (1.0 - f_d) / (1.0 - f_m)]
    d1 = E["wide"] - E["eps"]
    d2 = E["table"] - E["eps"]
    d3 = E["smeared"] - E["eps"]
    wq = lambda d: [float(np.sqrt((wc * d * d).sum() / wc.sum())), float((wc * d).sum() / wc.sum())]
    out["model"]["maps_against_the_main_one_rms_and_mean"] = {"wide": wq(d1), "table": wq(d2), "smeared": wq(d3)}
    log("model: generated mass outside the training core %.4f of the weight ; rms (mean) difference to the main map: wide %.4f (%+.4f), table %.4f (%+.4f), smeared %.4f (%+.4f)"
        % (out["model"]["generated_mass_outside_the_training_core"], *wq(d1), *wq(d2), *wq(d3)))
    # ---- the runs
    plan = [("ka", "_vtxdrop", None, (2,)), ("noeps", "_rule", None, (2,)), ("eps", "_rule", "eps", (2, 1, 3, 0)), ("table", "_rule", "table", (2,)),
            ("wide", "_rule", "wide", (2,)), ("smeared", "_rule", "smeared", (2,)), ("share", "_rule", "share", (2,))]
    if smoke:
        plan = [("ka", "_vtxdrop", None, (2,)), ("eps", "_rule", "eps", (2, 0)), ("table", "_rule", "table", (2,))]
    bz = ND.BlockD("Z")
    fields = {}
    for name, var, which, wins in plan:
        chain.w = w0_t if which is None else w0_t * torch.as_tensor(E[which], dtype=F64, device=DEV)
        bj = ND.BlockD("J", chain=chain, var=var)
        for wi in wins:
            tag = "%s_%s" % (name, ND.WNAME[wi])
            data = [bz.data(wi), bj.data(wi)]
            x, s = ND.run([bz, bj], data, tag, log, iters=int(os.environ.get("ND_ITERS", "60")), verbose=False)
            s["group_rows_used"] = [d["info"]["groups_used"] for d in data]
            s["phi_rows"] = [bz.nrow, bj.nrow]
            out["runs"][tag] = s
            out["classes"][tag] = VR.classes(bj, x, data[1])
            fields[tag] = x.cpu().numpy()
            c = out["classes"][tag]
            log("%-15s it %2d ; chi2 Z %s | J %s ; J group rows %d ; J classes (rows: residual MeV, chi2/row, variance data/model): %s   (%.0f s)"
                % (tag, s["iterations"], " ".join("%.1f" % v for v in s["chi2"][0]), " ".join("%.1f" % v for v in s["chi2"][1]), s["group_rows_used"][1],
                   " ; ".join("%s %d: %+.3f +- %.3f, %.1f, %.4f" % (kk, v["rows"], v["mean_residual_MeV"], v["mean_residual_error_MeV"], v["chi2_mean_per_row"], v["variance_data_over_model"]) for kk, v in c.items()),
                   time.time() - t0))
            json.dump(out, open(os.path.join(HERE, "ds_apply%s.json" % tag_out), "w", encoding="utf-8"), indent=1)
        del bj
        torch.cuda.empty_cache()
    chain.w = w0_t
    np.savez(os.path.join(HERE, "ds_apply_fields%s.npz" % tag_out), **{kk.replace(".", "p"): v for kk, v in fields.items()})
    # ---- known answer and predictions (not in the smoke: its plan is reduced and its pools are small)
    if not smoke:
        R, Cl = out["runs"], out["classes"]
        ref = json.load(open(os.path.join(STEP2, "nd_vtx_run.json"), encoding="utf-8"))
        e_s, sd_s = np.array(ref["runs"]["vtxdrop_n2.0"]["est"]), np.array(ref["runs"]["vtxdrop_n2.0"]["sd"])
        est = lambda t: np.array(R[t]["est"])
        sd = lambda t: np.array(R[t]["sd"])
        ka = float(np.max(np.abs(est("ka_n2.0") - e_s) / sd_s))
        out["KA1"] = {"largest_difference_in_posterior_errors": ka, "pass": bool(ka < 1e-4)}
        log("KA1: ka against the stored sandbox run, largest difference %.1e posterior errors -> %s" % (ka, ka < 1e-4))
        mv = est("eps_n2.0") - est("noeps_n2.0")
        s0 = sd("noeps_n2.0")
        pull = lambda a, b: (est(a) - est(b)) / sd(b)
        cls = lambda t, c, f: Cl[t][c][f]
        split = lambda t: cls(t, "mu_minus_one_bin_above", "mean_residual_MeV") - cls(t, "mu_minus_one_bin_below", "mean_residual_MeV")
        m_main = out["model"]["eps"]
        dn, dp = rec["signal_only_test"]["D_negative"]["predicted"], rec["signal_only_test"]["D_positive"]["predicted"]
        cow0, cow1 = cls("noeps_n2.0", "mu_minus_one_bin_below", "variance_data_over_model"), cls("eps_n2.0", "mu_minus_one_bin_below", "variance_data_over_model")
        sea0, sea1 = cls("noeps_n2.0", "mu_minus_one_bin_above", "variance_data_over_model"), cls("eps_n2.0", "mu_minus_one_bin_above", "variance_data_over_model")
        toward = abs(cow0 - 1.0) - abs(cow1 - 1.0)
        cv0, cv1 = R["noeps_n2.0"]["chi2"][1][2], R["eps_n2.0"]["chi2"][1][2]
        cm1 = R["eps_n2.0"]["chi2"][1][1]
        kin = lambda t: float(est(t)[16:24][INNER].mean())
        kw = [kin("eps_n1.5"), kin("eps_n2.0"), kin("eps_n2.5"), kin("eps_frozen")]
        pc = {c: pull("%s_n2.0" % c, "eps_n2.0") for c in ("table", "wide", "smeared", "share")}
        dscale = float((est("smeared_n2.0") - est("eps_n2.0"))[0:8].mean())
        Tst = {"PA1": {"largest_pull": float(np.max(np.abs((est("noeps_n2.0") - e_s) / sd_s))), "hit": bool(np.max(np.abs((est("noeps_n2.0") - e_s) / sd_s)) < 0.1)},
               "PA2": {"model_D_negative": m_main["mean_eps_D_negative"], "data_D_negative": dn, "model_D_positive": m_main["mean_eps_D_positive"], "data_D_positive": dp,
                       "hit": bool(abs(m_main["mean_eps_D_negative"] - dn) < 0.03 and abs(m_main["mean_eps_D_positive"] - dp) < 0.01)},
               "PA3": {"share_after": m_main["share_D_positive_after"], "hit": bool(0.54 <= m_main["share_D_positive_after"] <= 0.58)},
               "PA4": {"scale_moves_in_errors": [float(v) for v in mv[0:8] / s0[0:8]], "hit": bool(np.max(np.abs(mv[0:8] / s0[0:8])) < 0.5)},
               "PA5": {"K_inner_mean_move": float(mv[16:24][INNER].mean()), "hit": bool(0.0 <= mv[16:24][INNER].mean() <= 0.010)},
               "PA6": {"L_mean_move_MeV": float(1e3 * mv[24:32].mean()), "hit": bool(abs(1e3 * mv[24:32].mean()) < 1.0)},
               "PA7": {"cowboy_rows_variance_ratio": [cow0, cow1], "moved_towards_one_by": toward, "hit": bool(0.005 <= toward <= 0.04)},
               "PA8": {"seagull_rows_variance_ratio": [sea0, sea1], "hit": bool(abs(sea1 - sea0) < 0.01)},
               "PA9": {"chi2_variance_rows": [cv0, cv1], "hit": bool(cv0 - cv1 > 100.0 and cv1 > 400.0)},
               "PA10": {"chi2_mean_rows": cm1, "hit": bool(40.0 <= cm1 <= 90.0)},
               "PA11": {"split_MeV": [split("noeps_n2.0"), split("eps_n2.0")], "hit": bool(abs(split("eps_n2.0")) < 0.25)},
               "PA12": {"largest_pull": float(np.max(np.abs(pc["table"]))), "hit": bool(np.max(np.abs(pc["table"])) < 0.3)},
               "PA13": {"largest_pull": float(np.max(np.abs(pc["wide"]))), "hit": bool(np.max(np.abs(pc["wide"])) < 0.3)},
               "PA14": {"largest_pull": float(np.max(np.abs(pc["smeared"]))), "mean_scale_move": dscale, "hit": bool(np.max(np.abs(pc["smeared"])) < 0.3 and abs(dscale) < 3e-5)},
               "PA15": {"largest_pull": float(np.max(np.abs(pc["share"]))), "hit": bool(np.max(np.abs(pc["share"])) < 0.2)},
               "PA16": {"K_inner_by_window_n1.5_n2.0_n2.5_frozen": kw, "hit": bool(kw[0] < kw[1] < kw[2] < kw[3])}}
        out["tests"] = Tst
        out["moves_eps_minus_noeps_n2.0"] = {"scale": [float(v) for v in mv[0:8]], "K": [float(v) for v in mv[16:24]], "L_MeV": [float(1e3 * v) for v in mv[24:32]],
                                             "scale_in_errors": [float(v) for v in mv[0:8] / s0[0:8]], "K_in_errors": [float(v) for v in mv[16:24] / s0[16:24]],
                                             "L_in_errors": [float(v) for v in mv[24:32] / s0[24:32]], "largest_of_all_40_in_errors": float(np.max(np.abs(mv / s0)))}
        out["controls_against_main_in_errors"] = {c: {"scale": [float(v) for v in p[0:8]], "K": [float(v) for v in p[16:24]], "L": [float(v) for v in p[24:32]], "largest_of_all_40": float(np.max(np.abs(p)))}
                                                  for c, p in pc.items()}
        log("moves eps - noeps at n2.0: scale [1e-3] %s | K %s | L [MeV] %s" % (" ".join("%+.3f" % (1e3 * v) for v in mv[0:8]), " ".join("%+.4f" % v for v in mv[16:24]), " ".join("%+.2f" % (1e3 * v) for v in mv[24:32])))
        for c, p in pc.items():
            log("control %-8s against main: largest of the 40 %.2f posterior errors ; scale %s | K %s | L %s" % (c, np.max(np.abs(p)), " ".join("%+.2f" % v for v in p[0:8]), " ".join("%+.2f" % v for v in p[16:24]), " ".join("%+.2f" % v for v in p[24:32])))
        log("predictions: " + json.dumps(Tst))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "ds_apply%s.json" % tag_out), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
