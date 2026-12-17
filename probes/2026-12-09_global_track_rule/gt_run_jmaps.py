# -*- coding: utf-8 -*-
"""The row "how the loss of J/psi pairs without a global track is modelled", measured instead of bounded: the two-pass
solve 'main_n2.0' of gt_run.py repeated with each of the alternative pass maps of 2026-12-04 in place of the main one.
PROBE, GPU.

Why.  Section 12 of the NOTE measured the weight on against off: the Upsilon's combined delta moves by 0.36 (1e-4).
That is an upper bound of the row.  On 2026-12-04 three alternatives to the main map were built and used as controls
of the solve (`probes/2026-12-03_decay_point_selection/ds_apply.py`):
  table  the binned table of pass fractions (same training pairs, another functional form)      ds_pass_binned.npz
  wide   the same network trained on the wide mass window (another training sample)              ds_pass_net_wide.pt
  share  the main map times one constant per charge ordering (D > 0, D < 0) that makes the model's share of pairs
         bending apart equal to the data's (1.0487 and 0.9351, `ds_apply.json: model.constants_of_the_share_run`)
The fourth control of that day ("smeared": the map read at the kernel's pT) is not an alternative: the closed world of
2026-12-04 showed that a weight containing a measured pT must be read at the true kinematics.
Each of the three is one more reasonable way of doing the same thing, so the spread of the readings over them is the
size of the row.  The row is defined here, before any run, as the LARGEST absolute shift among the three against the
main map (the three are not independent draws; a root-mean-square would have no meaning).

What it does.  Imports gt_run (not modified), adds one run to its plan, replaces `DA.eps_net` (the only place where the
J/psi chain gets its pass weight, nt_model.build_chain) by the chosen map, writes `gt_run<TAG>_jm_<map>.json` and
`gt_fields<TAG>_jm_<map>.npz` (key `j<map>`), and a comparison with 'main_n2.0' in `gt_run_jmaps_<map><TAG>.json`.

Known answers (written 2026-12-09 before any run)
  KM1  GT_JM=main (the replacement calls the original function with the original network) reproduces 'main_n2.0' of
       `gt_run<TAG>.json`: largest difference below 1e-6 posterior errors.  Smoke pools are enough; run first.
  KM2  (full size; reported only on the smoke pools, which are other pairs) the mean of the map in use over the model
       pairs of the core, computed as ds_apply.model_summary computed it (bare-kernel mass within 0.060 GeV of
       3.0969; the chain's weights before the pass weight), equals the value recorded on 2026-12-04 within 1e-6:
       `ds_apply.json: model.<eps|table|wide|share>.mean_eps` (0.843560, 0.848058, 0.835156, and the share run's).
       Checked before the solve; if it fails at full size the solve is not started.
Predictions (written 2026-12-09 before any run; probabilities)
  PM1 (0.6) the common scale moves by less than 0.35 of its posterior error for each of the three maps (weight off
            moved it by 0.97; the maps differ from the main one by 3 % to 5 % of what "off" does to the mean pass
            rate of the pairs bending towards each other, but by 0.06 to 0.11 r.m.s. pair by pair).
  PM2 (0.7) the map 'share' moves every one of the 40 readings by less than 0.15 posterior errors.
  [after the templates and the fits, judged in the NOTE]
  PM3 (0.6) each of the three maps moves the Upsilon's combined delta by less than 0.12 (1e-4) in absolute value.
  PM4 (0.6) the largest of the three shifts of the Upsilon's combined delta is at least 0.03.
  PM5 (0.6) each of the three maps moves the Upsilon's combined s by less than 0.002.

usage: [NC_SMOKE=1] GT_JM=main|table|wide|share python -B gt_run_jmaps.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_run as GR  # noqa: E402

WHICH = os.environ.get("GT_JM", "table")
if WHICH not in ("main", "table", "wide", "share"):
    raise SystemExit("GT_JM must be main, table, wide or share")
NAME = "j" + WHICH
DA = GR.DA
P = DA.P
DS = os.path.dirname(os.path.abspath(DA.__file__))
ORIG = DA.eps_net
CALLS = {"n": 0, "mean": None, "core_mean": None}


def replacement(net, sc, D, ptp, ptn, ep, en):
    """The pass weight of the J/psi model pairs under the chosen map; same arguments as ds_apply.eps_net."""
    CALLS["n"] += 1
    if WHICH == "main":
        e = ORIG(net, sc, D, ptp, ptn, ep, en)
    elif WHICH == "table":
        T = dict(np.load(os.path.join(DS, "ds_pass_binned.npz")))
        e = P.binned_predict(T, D, ptp, ptn, ep, en)[0]
    elif WHICH == "wide":
        netw, scw = P.load_net(os.path.join(DS, "ds_pass_net_wide.pt"))
        e = ORIG(netw, scw, D, ptp, ptn, ep, en)
    else:
        c = json.load(open(os.path.join(DS, "ds_apply.json"), encoding="utf-8"))["model"]["constants_of_the_share_run"]
        e = ORIG(net, sc, D, ptp, ptn, ep, en) * np.where(np.asarray(D) > 0, c[0], c[1])
    e = np.asarray(e, dtype=np.float64)
    CALLS["last"] = e
    return e


def km2():
    """Mean of the map in use over the core of the model's pairs, as ds_apply.model_summary (run 'eps' etc.)."""
    import torch
    path = GR.ND.NJ.RES["J"]["cache"]
    chain = GR.ND.S2.Chain2(path)
    k = DA.model_kinematics(path)
    w0 = chain.w.cpu().numpy()
    core = (np.abs(DA.bare_mass(chain) - DA.M0) < DA.CORE).astype(np.float64)
    del chain
    torch.cuda.empty_cache()
    net, sc = P.load_net(os.path.join(DS, "ds_pass_net.pt"))
    e = replacement(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"])
    CALLS["n"] = 0
    rec = json.load(open(os.path.join(DS, "ds_apply.json"), encoding="utf-8"))["model"]
    want = rec["eps" if WHICH == "main" else WHICH]["mean_eps"]
    got = float((w0 * core * e).sum() / (w0 * core).sum())
    return {"pairs": int(w0.size), "mean_of_the_map_in_the_core": got, "recorded_2026-12-04": want, "abs_difference": abs(got - want),
            "judged": not GR.SMOKE, "pass": bool(abs(got - want) < 1e-6) or bool(GR.SMOKE)}


def main():
    base_tag = GR.TAG
    K2 = km2()
    print("KM2: " + json.dumps(K2), flush=True)
    if not K2["pass"]:
        raise SystemExit("KM2 failed at full size: the solve is not started")
    GR.PLAN[NAME] = GR.PLAN["main_n2.0"]
    GR.RUNS[:] = [NAME]
    GR.TAG = base_tag + "_jm_" + WHICH
    DA.eps_net = replacement
    try:
        GR.main()
    except KeyError as e:                                  # the tests block of gt_run.main (needs the main plan's runs)
        print("tests block of gt_run.main skipped (%s is not part of this variant)" % e, flush=True)
    new = json.load(open(os.path.join(HERE, "gt_run%s_jm_%s.json" % (base_tag, WHICH)), encoding="utf-8"))["runs"][NAME]
    ref = json.load(open(os.path.join(HERE, "gt_run%s.json" % base_tag), encoding="utf-8"))["runs"]["main_n2.0"]
    E, E0, SD = np.array(new["est"]), np.array(ref["est"]), np.array(ref["sd"])
    d = (E - E0) / SD
    out = {"label": "probe; the J/psi model with another pass map; data readings are not results", "run": NAME, "map": WHICH,
           "calls_of_the_replacement_inside_the_solve": CALLS["n"], "pairs": K2["pairs"],
           "largest_move_in_posterior_errors": float(np.max(np.abs(d[:40]))),
           "scale_moves": [float(v) for v in d[0:8]], "K_moves": [float(v) for v in d[16:24]], "L_moves": [float(v) for v in d[24:32]],
           "common_scale_move_in_errors": float(d[40]), "common_scale_1e-3": [float(1e3 * E[40]), float(1e3 * E0[40])],
           "L_mean_MeV": [float(1e3 * E[24:32].mean()), float(1e3 * E0[24:32].mean())],
           "K_inner_mean": [float(E[18:22].mean()), float(E0[18:22].mean())],
           "chi2": new["chi2"], "chi2_main": ref["chi2"]}
    T = out["tests"] = {}
    T["KM2"] = K2
    if WHICH == "main":
        T["KM1"] = {"largest_difference_in_posterior_errors": out["largest_move_in_posterior_errors"], "pass": bool(out["largest_move_in_posterior_errors"] < 1e-6)}
    else:
        T["PM1"] = {"common_scale_move_in_errors": out["common_scale_move_in_errors"], "hit_for_this_map": bool(abs(out["common_scale_move_in_errors"]) < 0.35)}
        if WHICH == "share":
            T["PM2"] = {"largest_move_in_posterior_errors": out["largest_move_in_posterior_errors"], "hit": bool(out["largest_move_in_posterior_errors"] < 0.15)}
    json.dump(out, open(os.path.join(HERE, "gt_run_jmaps_%s%s.json" % (WHICH, base_tag)), "w", encoding="utf-8"), indent=1)
    print("map %s: largest move %.3g posterior errors ; common scale %+.3f errors ; mean L %+.3f MeV ; inner K %+.4f"
          % (WHICH, out["largest_move_in_posterior_errors"], out["common_scale_move_in_errors"], out["L_mean_MeV"][0] - out["L_mean_MeV"][1], out["K_inner_mean"][0] - out["K_inner_mean"][1]), flush=True)
    print("tests: " + json.dumps(T), flush=True)


if __name__ == "__main__":
    main()
