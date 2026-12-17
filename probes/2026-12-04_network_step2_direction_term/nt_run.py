# -*- coding: utf-8 -*-
"""Step two of the network route with the direction term written in: known answers, closed worlds, data (probe; GPU).

Decision (Ziqing 2026-12-04): "写进，力臂固定".  The model is nt_model.py; the lever arm is lever_arm_map.json.
Label: probe; my implementation and my check (Fable), no second implementation.  Data readings are not results.
The run of record before this one: probes/2026-12-03_decay_point_selection/ds_apply.py ("eps": J/psi data moved to the
decay point, pairs that cannot be moved dropped, model weight times the pass rate; windows n = 1.5, 2, 2.5 sigma68 and
the frozen one).  Here: the same data rows, the same weights, the same prior; the term is in both chains (Z, J/psi).

Stages (NT_STAGE):
  ka      the map file, the chains, the direction noise, the term at the fields of record (no solve)
  closed  closed worlds at n = 2, straight-line background (as nd_step2.stage_world):
            W1  the term in the world and in the fit, rows at the truth
            W1 pass 1 / pass 2: the same pseudo-data solved the way the data are (rows from the kernel's own random
                part, solve; rows at that solution, solve again)
            W2  the term in the world, not in the fit: what the fit of record does on such a world
            W0  no term anywhere
            three noise replicas of W1 (seeds 20261821 + k; not used before)
  data    every window in two passes (main model); at n = 2 the control driver, the control without the split, the
          term off, and one exploratory forward reading (the field E turns the direction as well)
  ten     the ten points of dc_width.py (ratio of the peak's width between the two charge orderings) read on the
          written-in model, against the data's

Known answers.  KN1 to KN6 and KD1 were written before any run.  The first smoke of stage ka (small pools, the term
without the split; log_ka_smoke_first_without_split.txt) failed KN2 for the Z chain: my statement about the Z cache
was wrong (nc_extract.py takes the kernel's phi for the positive muon's bin and the generated phi for the negative
muon's; nj_extract.py takes the generated phi for both).  KN2 stays as written and counts as failed for the Z; KN2b
measures what the difference does.  Following that failure I read the kernel's source and found that it draws d_phi
from the simulation's total distribution, independently of the momentum: the term on top of it counts the direction
spread twice.  The split (nt_model.py) and KS1, KS2, KN2b, KT3 were written then -- after that smoke, before any run
on the full pools.
  KN1  lever_arm_map.json equals the measured maps exactly (eight arrays); the measured file has the recorded sha256.
  KN2  both chains: with the term off, rows recomputed from the generated phi equal the cached rows for every pair.
  KN2b Z chain, term off, fields of record: with the rows taken from the generated phi of both muons each of the
       three chi2 differs from the cached rows' by less than 0.5, and only the positive muon's bin differs.
  KN3  both chains: lever arm zero, no split, main driver: the mass equals the parent's within 1e-12 GeV (first chunk).
  KN4  both chains: a constant lever arm of 7 cm (no split) is read back from the cos D' that enters the mass within 1e-6.
  KN5  term off, fields of record (eps_n2.0): the six chi2 (Z and J/psi) equal the record's within 0.02.
  KN6  main driver WITHOUT the split at the fields of record, blocks built with the term off (as fd_forward.py): the
       J/psi's three chi2 equal that script's forward "all" (fd_forward.json) within 0.02.
  KS1  the premise of the split: the kernel's own D_kernel - D_gen of a pair, in units of the simulation's total
       spread for that pair (from the map), has a central-68% half-width of 1 within 10%, in both pools.
  KS2  the construction: with the split, f (D_kernel - D_gen) + rotation (kernel's random part) has the same
       central-68% half-width as the kernel's own D_kernel - D_gen within 3%, in both pools.
  KT3  stage ten: main driver without the split at the fields of record reproduces the ten model points of
       fd_tenpoints.json ("all") within 1e-9.
  KD1  data stage, term off through this module: the 40 estimates at n = 2 equal the record's within 1e-4 posterior errors.
Written before any run (2026-12-04; probability).  PK1, PK2, PC1 to PC5, PD3, PD6, PD7, PE1 are as first written; PD1,
PD2, PD4, PD5, PD8 had been written for the model without the split and were rewritten for the model with it (the old
ranges are in brackets); PK3, PD9, PT5, PT6 are new.  All of it before any run on the full pools.
  PK1 (0.7)  rms over the pool of the change of a pair's mass by the term alone (no split), fields of record: J/psi
             0.6 to 2.5 MeV, Z 0.2 to 2.0 MeV.
  PK2 (0.8)  Z: each of its three chi2 changes by less than 1.0 when the term is switched on at the fields of record.
  PK3 (0.7)  forward at the fields of record, main with the split against main without: chi2 of the J/psi group
             variance rows lower by 6 to 25 (a single shrink factor for the whole pool gave 14.2).
  PC1 (0.8)  no noise: W1 and W0 return the same 40 estimates within 0.3 posterior errors.
  PC2 (0.8)  no noise: pass 2 equals the fit with the rows at the truth within 0.02 posterior errors, pass 1 equals
             pass 2 within 0.05.
  PC3 (0.7)  W2 shows the data's symptom: asymmetry between +0.09 and +0.14, split between +0.25 and +0.50 MeV, chi2
             of the J/psi group variance rows above 600.
  PC4 (0.6)  W2: K averaged over the four bins with |eta| < 1.2 comes out 0.002 to 0.012 above W1's.
  PC5 (0.6)  three noise replicas of W1: the pulls of scale, K and L have rms between 0.5 and 1.3 each (24 numbers each).
  PD1 (0.7)  n = 2, main: chi2 of the J/psi group variance rows between 82 and 100 [96 to 110], of the group mean
             rows between 48 and 55.
  PD2 (0.7)  n = 2, main: the Z's three chi2 within 2.0 [1.0] of the sandbox's refit "all" (3567.7, 339.2, 312.6),
             where the Z chain had no term.
  PD3 (0.75) the fixed point: in every window the largest move of the 40 estimates from pass 1 to pass 2 is below 0.02
             posterior errors, and after pass 2 fewer than 200 pairs (both pools) would change row again.
  PD4 (0.7)  n = 2, main: K averaged over the four bins with |eta| < 1.2 between 0.0745 and 0.0785 [0.0735 to 0.0770]
             (sandbox without the split 0.0753; record 0.0802).
  PD5 (0.6)  every window: that average falls against the record by 0.002 to 0.007 [0.003 to 0.008]; its difference
             between n = 2.5 and n = 1.5 stays above 0.010 (no plateau).
  PD6 (0.6)  every window: chi2 of the J/psi group variance rows falls below a quarter of the record's.
  PD7 (0.5)  n = 2, main: the split between 0.10 and 0.32 MeV (sandbox 0.212 +- 0.096).
  PD8 (0.6)  n = 2: the J/psi group variance rows prefer the main driver to the control (chi2 lower by 1 to 6).
  PD9 (0.6)  n = 2: without the split the chi2 of the J/psi group variance rows is higher than main's by 5 to 20, and
             K averaged over |eta| < 1.2 lower than main's by 0.0003 to 0.0015.
  PE1 (0.6)  exploratory, forward at the main solution: letting the field E turn the direction too lowers the split by
             0.25 to 0.60 MeV and raises the chi2 of the J/psi group mean rows by more than 8.
  PD10 (0.7) added after stage ka on the full pools, where KN2b failed (the Z's phi-row chi2 moved by -3.39 when the
             rows were taken from the generated phi of both muons; my line was 0.5), and before the data stage: with
             the term off, the fit with those rows ("off_gen") returns the 40 estimates of the fit with the cached
             rows within 0.05 posterior errors.
  PT5 (0.7)  ten points, fields of record: one lever arm fitted to the main model's points between 11.5 and 12.0 cm
             (without the split 11.64; the data 12.14 +- 0.22).
  PT6 (0.6)  ten points: chi2 of the data's points against the main model's (errors of both) between 22 and 34
             (without the split 29.7), and lower for the main driver than for the control.
usage: NT_STAGE=ka|closed|data|ten python -B nt_run.py   (NC_SMOKE=1: the small pools, wiring only; ND_ITERS caps the solver)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nt_model as M  # noqa: E402

FF, ND, S2, DS = M.FF, M.ND, M.S2, M.DS
T64, CHUNK, SMOKE, TAG, NE, NP = M.T64, M.CHUNK, M.SMOKE, M.TAG, M.NE, M.NP
STAGE = os.environ.get("NT_STAGE", "ka")
ITERS = int(os.environ.get("ND_ITERS", "60"))
INNER = [2, 3, 4, 5]
SEED = 20261821
E = lambda s: np.array(s["est"])
SD = lambda s: np.array(s["sd"])
k_inner = lambda s: float(E(s)[16:24][INNER].mean())
fmt = lambda v, f="%.2f": " ".join(f % a for a in v)


def dump(out, name):
    json.dump(out, open(os.path.join(HERE, "%s%s.json" % (name, TAG)), "w", encoding="utf-8"), indent=1)


def s68w(v, w):
    """Half the distance between the weighted 15.865% and 84.135% quantiles."""
    o = np.argsort(v)
    c = np.cumsum(w[o])
    lo, hi = np.interp([0.15865 * c[-1], 0.84135 * c[-1]], c, v[o])
    return 0.5 * float(hi - lo)


def short(r):
    c = r["classes"]
    g = lambda k: "%+.3f, %.4f" % (c[k]["mean_residual_MeV"], c[k]["variance_data_over_model"]) if k in c else "-"
    return ("J [phi rows, group means, group variances] %.1f %.1f %.1f | same %s | above %s | below %s | split %+.3f +- %.3f MeV | asymmetry %+.4f"
            % (*r["chi2"], g("same_phi_bin"), g("mu_minus_one_bin_above"), g("mu_minus_one_bin_below"), r["split_MeV"], r["split_error_MeV"], r["asymmetry"]))


# ------------------------------------------------------------------------------------------------ ka
def stage_ka():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; the term written into the model of the network route; data readings are not results", "smoke": SMOKE, "pool": {}}
    M.write_map()
    maps = M.load_map()
    npz = np.load(M.MAP_NPZ)
    d = max(float(np.max(np.abs(maps[k] - npz[k]))) for k in M.MAP_KEYS)
    out["KN1"] = {"largest_difference": d, "arrays": len(M.MAP_KEYS), "sha256": M.MAP_SHA256, "pass": bool(d == 0.0)}
    log("KN1: lever_arm_map.json against the measured maps (%d arrays), largest difference %.1e -> %s ; lever arm %s, %.2f to %.2f cm"
        % (len(M.MAP_KEYS), d, d == 0.0, maps["r_p_cm"].shape, maps["r_p_cm"].min(), maps["r_p_cm"].max()))
    x0 = T64(np.load(os.path.join(DS, "ds_apply_fields%s.npz" % TAG))["eps_n2p0"])
    chains = {res: M.build_chain(res, maps) for res in ("Z", "J")}
    kn = {k: {} for k in ("KN2", "KN3", "KN4", "KS1", "KS2")}
    for res, ch in chains.items():
        # KN2: the cached rows against the rows from the generated phi
        ch.mode = "off"
        rg = ch.rows(None)
        jp = lambda r: (r // (NP * NE)) % NP
        nd, npos, nneg = int((rg != ch.row0).sum()), int((jp(rg) != jp(ch.row0)).sum()), int(((rg % NP) != (ch.row0 % NP)).sum())
        kn["KN2"][res] = {"pairs_whose_row_differs": nd, "positive_muon_bin_differs": npos, "negative_muon_bin_differs": nneg, "pairs": ch.n}
        # KN3, KN4: no split
        ch.mode = M.MAIN
        ch.set_split(False)
        ch.set_lever(constant=0.0)
        sl = slice(0, min(CHUNK, ch.n))
        vals = ch.gather(x0, sl)
        with torch.no_grad():
            d3 = float(torch.max(torch.abs(ch.mass(vals, sl) - S2.Chain2.mass(ch, vals, sl))))
        kn["KN3"][res] = d3
        got = FF.pool_regression(ch, 7.0)                                   # leaves the control driver and a constant lever arm
        kn["KN4"][res] = got
        ch.mode = M.MAIN
        ch.set_lever()
        rms0, rel0 = ch.mass_shift(x0)                                      # the term alone
        ch.set_split(True)
        rms1, rel1 = ch.mass_shift(x0)                                      # the term with the split
        changed = int((ch.rows(x0) != ch.row0).sum())
        # KS1, KS2: the direction noise of the pair in units of the simulation's total spread
        own, rot = ch.direction_noise()
        w = ch.w.cpu().numpy()
        ok = (np.abs(np.cos(ch.d_rec_np)) < 0.9999) & (w > 0)
        t, f = ch.sig_tot_np[ok], ch.split_np[ok]
        own, rot, w = own[ok], rot[ok], w[ok]
        a = {"kernel_own": s68w(own / t, w), "written_in": s68w((f * own + rot) / t, w), "counted_twice": s68w((own + rot) / t, w),
             "independent_part": s68w(f * own / t, w), "rotation": s68w(rot / t, w), "kernel_own_rad": s68w(own, w), "rotation_rad": s68w(rot, w),
             "split_factor_weighted_mean": float((w * f).sum() / w.sum()), "split_factor_quantiles_5_50_95": [float(v) for v in np.quantile(f, [0.05, 0.5, 0.95])],
             "pairs_used": int(ok.sum())}
        a["written_in_over_kernel_own"] = a["written_in"] / a["kernel_own"]
        a["counted_twice_over_kernel_own"] = a["counted_twice"] / a["kernel_own"]
        kn["KS1"][res], kn["KS2"][res] = a["kernel_own"], a["written_in_over_kernel_own"]
        lev = np.concatenate([ch.lever_np["p"], ch.lever_np["n"]])
        ww = np.tile(ch.w.cpu().numpy(), 2)
        out["pool"][res] = {"pairs": ch.n, "lever_arm_cm_weighted_mean": float((ww * lev).sum() / ww.sum()),
                            "lever_arm_cm_quantiles_5_50_95": [float(v) for v in np.quantile(lev, [0.05, 0.5, 0.95])],
                            "rms_mass_change_MeV_term_alone": 1e3 * rms0, "rms_relative_mass_change_term_alone": rel0,
                            "rms_mass_change_MeV_written_in": 1e3 * rms1, "rms_relative_mass_change_written_in": rel1,
                            "pairs_whose_row_changes": changed, "direction_noise": a}
        log("%s: %d pairs ; lever arm weighted mean %.2f cm (5/50/95%% %s) ; rms change of the mass: term alone %.3f MeV (relative %.2e), written in %.3f MeV ; %d pairs change row"
            % (res, ch.n, out["pool"][res]["lever_arm_cm_weighted_mean"], fmt(out["pool"][res]["lever_arm_cm_quantiles_5_50_95"], "%.1f"), 1e3 * rms0, rel0, 1e3 * rms1, changed))
        log("   KN2 rows differ for %d pairs (positive muon's bin %d, negative muon's %d) ; KN3 %.1e GeV ; KN4 %.8f cm" % (nd, npos, nneg, d3, got))
        log("   direction noise of the pair [units of the simulation's total]: kernel's own %.4f (%.3e rad) ; written in %.4f (ratio %.4f) ; counted twice %.4f (ratio %.4f) ; "
            "independent part %.4f, rotation %.4f (%.3e rad) ; split factor mean %.4f, 5/50/95%% %s   (%.0f s)"
            % (a["kernel_own"], a["kernel_own_rad"], a["written_in"], a["written_in_over_kernel_own"], a["counted_twice"], a["counted_twice_over_kernel_own"],
               a["independent_part"], a["rotation"], a["rotation_rad"], a["split_factor_weighted_mean"], fmt(a["split_factor_quantiles_5_50_95"], "%.3f"), time.time() - t0))
        del own, rot, w, t, f, rg
    out["KN2"] = {"by_chain": kn["KN2"], "pass": bool(all(v["pairs_whose_row_differs"] == 0 for v in kn["KN2"].values()))}
    out["KN3"] = {"largest_mass_difference_GeV": kn["KN3"], "pass": bool(max(kn["KN3"].values()) < 1e-12)}
    out["KN4"] = {"read_back_cm": kn["KN4"], "pass": bool(max(abs(v - 7.0) for v in kn["KN4"].values()) < 1e-6)}
    out["KS1"] = {"kernel_own_in_units_of_the_simulations_total": kn["KS1"], "pass": bool(all(0.9 <= v <= 1.1 for v in kn["KS1"].values()))}
    out["KS2"] = {"written_in_over_kernel_own": kn["KS2"], "pass": bool(all(abs(v - 1.0) < 0.03 for v in kn["KS2"].values()))}
    # ---- the fields of record; blocks built with the term off (the record's rows and weights)
    for ch in chains.values():
        ch.mode = "off"
        ch.point(None)
    blocks = M.build_blocks(chains["Z"], chains["J"])
    data = [B.data(2) for B in blocks]
    chi2 = lambda: [B.chi2(B.stats(x0), dd) for B, dd in zip(blocks, data)]
    F = out["forward_at_the_fields_of_record"] = {}
    F["off"] = {"chi2": chi2(), "J": FF.reading(blocks[1], x0, data[1])}
    log("fields of record, term off        : Z %s | %s" % (fmt(F["off"]["chi2"][0]), short(F["off"]["J"])))
    chz = chains["Z"]
    chz.bin = chz.rows(None)                                                # mode off: the generated phi of both muons
    FF.repoint(blocks[0])
    cg = blocks[0].chi2(blocks[0].stats(x0), data[0])
    chz.point(None)
    FF.repoint(blocks[0])
    dg = [b - a for a, b in zip(F["off"]["chi2"][0], cg)]
    z2 = kn["KN2"]["Z"]
    out["KN2b"] = {"chi2_Z_rows_from_generated_phi": cg, "minus_cached_rows": dg, "pairs_whose_row_differs": z2["pairs_whose_row_differs"],
                   "pass": bool(max(abs(v) for v in dg) < 0.5 and z2["negative_muon_bin_differs"] == 0)}
    log("KN2b: Z, term off, rows from the generated phi of both muons: %s (minus the cached rows' %s) -> %s" % (fmt(cg), fmt(dg, "%+.3f"), out["KN2b"]["pass"]))
    for name, mode, split in (("no split", M.MAIN, False), ("main", M.MAIN, True), ("control", M.CONTROL, True)):
        moved = M.set_model(blocks, mode, x0, split)
        F[name] = {"chi2": chi2(), "J": FF.reading(blocks[1], x0, data[1]), "pairs_whose_row_changed": moved}
        log("fields of record, %-16s: Z %s | %s" % (name, fmt(F[name]["chi2"][0]), short(F[name]["J"])))
    M.set_model(blocks, "off")
    P_ = out["predictions"] = {}
    pj, pz = out["pool"]["J"]["rms_mass_change_MeV_term_alone"], out["pool"]["Z"]["rms_mass_change_MeV_term_alone"]
    P_["PK1"] = {"J_MeV": pj, "Z_MeV": pz, "hit": bool(0.6 <= pj <= 2.5 and 0.2 <= pz <= 2.0)}
    dz = [b - a for a, b in zip(F["off"]["chi2"][0], F["main"]["chi2"][0])]
    P_["PK2"] = {"Z_chi2_changes": dz, "hit": bool(max(abs(v) for v in dz) < 1.0)}
    dv = F["no split"]["chi2"][1][2] - F["main"]["chi2"][1][2]
    P_["PK3"] = {"no_split_minus_main": dv, "hit": bool(6.0 <= dv <= 25.0)}
    if not SMOKE:
        rec = json.load(open(os.path.join(DS, "ds_apply.json"), encoding="utf-8"))["runs"]["eps_n2.0"]["chi2"]
        d5 = max(abs(a - b) for A, B_ in zip(F["off"]["chi2"], rec) for a, b in zip(A, B_))
        out["KN5"] = {"largest_difference": d5, "pass": bool(d5 < 0.02)}
        fwd = json.load(open(os.path.join(M.FD, "fd_forward.json"), encoding="utf-8"))["forward"]["all"]["chi2"]
        d6 = max(abs(a - b) for a, b in zip(F["no split"]["chi2"][1], fwd))
        out["KN6"] = {"largest_difference": d6, "pass": bool(d6 < 0.02)}
        log("KN5: term off against the record, largest chi2 difference %.4f -> %s ; KN6: no split against fd_forward.json, %.4f -> %s" % (d5, d5 < 0.02, d6, d6 < 0.02))
    log("known answers: " + json.dumps({k: out[k]["pass"] for k in sorted(out) if k[:2] in ("KN", "KS")}))
    log("predictions: " + json.dumps(P_))
    out["wall_s"] = time.time() - t0
    dump(out, "nt_ka")


# ------------------------------------------------------------------------------------------------ closed worlds
def pseudo(blocks, wi, scn, seed):
    data = []
    for i, B in enumerate(blocks):
        d = B.pseudo(wi, scn, None if seed is None else seed + 17 * i)
        r = B.data(wi)                                                      # the call pseudo() made itself; gives the used rows
        d["ok"], d["S0"] = r["ok"], r["S0"]
        data.append(d)
    return data


def stage_closed():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; closed worlds with the direction term", "smoke": SMOKE, "seed": SEED, "worlds": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    for ch in (chz, chj):
        ch.point("truth")
    blocks = M.build_blocks(chz, chj)
    xt = S2.truth_vector(chz)
    R = out["worlds"]

    def fit(tag, data):
        x, s = ND.run(blocks, data, tag, log, xt, iters=ITERS)
        s["J"] = FF.reading(blocks[1], x, data[1])
        log("   %s: %s   (%.0f s)" % (tag, short(s["J"]), time.time() - t0))
        R[tag] = s
        dump(out, "nt_closed")
        return x, s

    M.set_model(blocks, M.MAIN, "truth")
    d1 = pseudo(blocks, 2, "line", None)
    _, s1 = fit("W1", d1)
    ca = M.set_model(blocks, M.MAIN, None)
    xa, sa = fit("W1 pass 1", d1)
    cb = M.set_model(blocks, M.MAIN, xa)
    del xa
    _, sb = fit("W1 pass 2", d1)
    out["rows"] = {"pairs_changed_truth_to_pass_1": ca, "pairs_changed_pass_1_to_pass_2": cb}
    M.set_model(blocks, "off")
    _, s2 = fit("W2", d1)
    d0 = pseudo(blocks, 2, "line", None)
    _, s0 = fit("W0", d0)
    M.set_model(blocks, M.MAIN, "truth")
    noisy = []
    for k in range(1 if SMOKE else 3):
        noisy.append(fit("W1 seed %d" % (SEED + k), pseudo(blocks, 2, "line", SEED + k))[1])
    # ---- readings
    T = out["tests"] = {}
    m10 = float(np.max(np.abs(E(s1) - E(s0)) / SD(s1)))
    T["PC1"] = {"largest_difference_in_posterior_errors": m10, "hit": bool(m10 < 0.3)}
    mb1 = float(np.max(np.abs(E(sb) - E(s1)) / SD(s1)))
    mab = float(np.max(np.abs(E(sa) - E(sb)) / SD(sb)))
    T["PC2"] = {"pass_2_against_rows_at_truth": mb1, "pass_1_against_pass_2": mab, "hit": bool(mb1 < 0.02 and mab < 0.05)}
    j2 = s2["J"]
    T["PC3"] = {"asymmetry": j2["asymmetry"], "split_MeV": j2["split_MeV"], "chi2_group_variance_rows": j2["chi2"][2],
                "hit": bool(0.09 <= j2["asymmetry"] <= 0.14 and 0.25 <= j2["split_MeV"] <= 0.50 and j2["chi2"][2] > 600.0)}
    dk = k_inner(s2) - k_inner(s1)
    T["PC4"] = {"K_inner_W2_minus_W1": dk, "K_by_bin_W2_minus_W1": [float(v) for v in (E(s2) - E(s1))[16:24]],
                "scale_W2_minus_W1_in_errors": [float(v) for v in ((E(s2) - E(s1)) / SD(s1))[0:8]],
                "L_W2_minus_W1_MeV": [float(1e3 * v) for v in (E(s2) - E(s1))[24:32]], "hit": bool(0.002 <= dk <= 0.012)}
    rms = lambda i: float(np.sqrt(np.mean(np.square([v for r in noisy for v in r["pull"][i:i + 8]]))))
    out["pull_rms"] = {"scale": rms(0), "K": rms(16), "L": rms(24), "d": rms(8)}
    T["PC5"] = {"pull_rms": out["pull_rms"], "hit": bool(all(0.5 <= out["pull_rms"][k] <= 1.3 for k in ("scale", "K", "L")))}
    out["truth_K"] = s1["truth"][16:24]
    for n, s in (("W0", s0), ("W1", s1), ("W1 pass 2", sb), ("W2", s2)):
        log("%-10s K %s | scale minus truth [errors] %s" % (n, fmt(E(s)[16:24], "%.4f"), fmt(((E(s) - np.array(s["truth"])) / SD(s))[0:8], "%+.2f")))
    log("rows changed: truth -> pass 1 %s ; pass 1 -> pass 2 %s" % (ca, cb))
    log("tests: " + json.dumps(T))
    out["wall_s"] = time.time() - t0
    dump(out, "nt_closed")


# ------------------------------------------------------------------------------------------------ data
def stage_data():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; step two on data with the direction term written in; data readings are not results", "smoke": SMOKE,
           "main_driver": M.MAIN, "control_driver": M.CONTROL, "runs": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    R, fields = out["runs"], {}

    def solve(tag, wi):
        blocks = M.build_blocks(chz, chj)
        data = [B.data(wi) for B in blocks]
        x, s = ND.run(blocks, data, tag, log, iters=ITERS)
        s["J"] = FF.reading(blocks[1], x, data[1])
        log("   %s: %s   (%.0f s)" % (tag, short(s["J"]), time.time() - t0))
        return blocks, data, x, s

    def setup(mode, split):
        for ch in chains:
            ch.mode = mode
            ch.set_split(split)
            ch.point(None)

    for wi in ((2, 0) if SMOKE else (2, 1, 3, 0)):
        w = ND.WNAME[wi]
        setup(M.MAIN, True)
        blocks, data, xa, sa = solve("main_%s pass 1" % w, wi)
        del blocks, data
        torch.cuda.empty_cache()
        moved = [ch.point(xa) for ch in chains]
        del xa
        blocks, data, xb, sb = solve("main_%s" % w, wi)
        again = [int((ch.rows(xb) != ch.bin).sum()) for ch in chains]
        sb["pass_1"] = {"est": sa["est"], "chi2": sa["chi2"], "pairs_whose_row_changed_before_pass_2": moved, "pairs_whose_row_would_change_again": again,
                        "largest_move_in_posterior_errors": float(np.max(np.abs(E(sb) - E(sa)) / SD(sb)))}
        log("   fixed point %s: pairs re-rowed before pass 2 %s, again after it %s ; largest move pass 1 -> 2 %.4f posterior errors"
            % (w, moved, again, sb["pass_1"]["largest_move_in_posterior_errors"]))
        R["main_%s" % w], fields["main_%s" % w] = sb, xb.cpu().numpy()
        if wi == 2:                                                         # exploratory: the field E turns the direction as well (forward)
            M.set_model(blocks, "all+E", xb)
            r = FF.reading(blocks[1], xb, data[1])
            r["chi2_Z"] = blocks[0].chi2(blocks[0].stats(xb), data[0])
            out["E_turns_the_direction_too_forward_n2.0"] = r
            log("   exploratory, E turns the direction too (forward): Z %s | %s" % (fmt(r["chi2_Z"], "%.1f"), short(r)))
        del blocks, data, xb
        torch.cuda.empty_cache()
        dump(out, "nt_data")
    plan = (("control", M.CONTROL, True), ("no_split", M.MAIN, False), ("off", "off", True), ("off_gen", "off", True))
    for name, mode, split in (plan[:1] + plan[3:] if SMOKE else plan):
        setup(mode, split)
        if name == "off_gen":                                               # term off, rows from the generated phi of both muons (the main model's convention)
            for ch in chains:
                ch.bin = ch.rows(None)
        blocks, data, x, s = solve("%s_n2.0" % name, 2)
        R["%s_n2.0" % name], fields["%s_n2.0" % name] = s, x.cpu().numpy()
        del blocks, data, x
        torch.cuda.empty_cache()
        dump(out, "nt_data")
    np.savez(os.path.join(HERE, "nt_fields%s.npz" % TAG), **{k.replace(".", "p"): v for k, v in fields.items()})
    if not SMOKE:
        rec = json.load(open(os.path.join(DS, "ds_apply.json"), encoding="utf-8"))["runs"]
        sand = json.load(open(os.path.join(M.FD, "fd_forward.json"), encoding="utf-8"))["refit"]["all"]
        T = out["tests"] = {}
        ro = rec["eps_n2.0"]
        kd1 = float(np.max(np.abs(E(R["off_n2.0"]) - E(ro)) / SD(ro)))
        T["KD1"] = {"largest_difference_in_posterior_errors": kd1, "pass": bool(kd1 < 1e-4)}
        m = R["main_n2.0"]
        T["PD1"] = {"chi2_J": m["chi2"][1], "hit": bool(82.0 <= m["chi2"][1][2] <= 100.0 and 48.0 <= m["chi2"][1][1] <= 55.0)}
        dz = [a - b for a, b in zip(m["chi2"][0], sand["chi2_Z"])]
        T["PD2"] = {"chi2_Z": m["chi2"][0], "minus_the_sandbox": dz, "hit": bool(max(abs(v) for v in dz) < 2.0)}
        fp = {w: R["main_%s" % w]["pass_1"] for w in ND.WNAME}
        T["PD3"] = {"largest_move": {w: fp[w]["largest_move_in_posterior_errors"] for w in fp}, "would_change_again": {w: fp[w]["pairs_whose_row_would_change_again"] for w in fp},
                    "hit": bool(all(fp[w]["largest_move_in_posterior_errors"] < 0.02 and sum(fp[w]["pairs_whose_row_would_change_again"]) < 200 for w in fp))}
        T["PD4"] = {"K_inner": k_inner(m), "hit": bool(0.0745 <= k_inner(m) <= 0.0785)}
        fall = {w: k_inner(rec["eps_%s" % w]) - k_inner(R["main_%s" % w]) for w in ND.WNAME}
        slope = k_inner(R["main_n2.5"]) - k_inner(R["main_n1.5"])
        T["PD5"] = {"K_inner_record": {w: k_inner(rec["eps_%s" % w]) for w in ND.WNAME}, "K_inner_main": {w: k_inner(R["main_%s" % w]) for w in ND.WNAME}, "fall": fall,
                    "n2.5_minus_n1.5": slope, "hit": bool(all(0.002 <= v <= 0.007 for v in fall.values()) and slope > 0.010)}
        ratio = {w: R["main_%s" % w]["chi2"][1][2] / rec["eps_%s" % w]["chi2"][1][2] for w in ND.WNAME}
        T["PD6"] = {"chi2_J_group_variance_rows_main": {w: R["main_%s" % w]["chi2"][1][2] for w in ND.WNAME},
                    "record": {w: rec["eps_%s" % w]["chi2"][1][2] for w in ND.WNAME}, "ratio": ratio, "hit": bool(all(v < 0.25 for v in ratio.values()))}
        T["PD7"] = {"split_MeV": m["J"]["split_MeV"], "error_MeV": m["J"]["split_error_MeV"], "hit": bool(0.10 <= m["J"]["split_MeV"] <= 0.32)}
        dc = R["control_n2.0"]["chi2"][1][2] - m["chi2"][1][2]
        T["PD8"] = {"control_minus_main": dc, "hit": bool(1.0 <= dc <= 6.0)}
        dn, dkn = R["no_split_n2.0"]["chi2"][1][2] - m["chi2"][1][2], k_inner(m) - k_inner(R["no_split_n2.0"])
        T["PD9"] = {"no_split_minus_main_chi2": dn, "main_minus_no_split_K_inner": dkn, "hit": bool(5.0 <= dn <= 20.0 and 0.0003 <= dkn <= 0.0015)}
        ex = out["E_turns_the_direction_too_forward_n2.0"]
        ds_, dm = m["J"]["split_MeV"] - ex["split_MeV"], ex["chi2"][1] - m["chi2"][1][1]
        T["PE1"] = {"fall_of_the_split_MeV": ds_, "rise_of_chi2_group_mean_rows": dm, "hit": bool(0.25 <= ds_ <= 0.60 and dm > 8.0),
                    "share_of_the_lever_arm_that_nulls_the_split": m["J"]["split_MeV"] / ds_ if ds_ else None,
                    "its_error": m["J"]["split_error_MeV"] / abs(ds_) if ds_ else None}
        mv = lambda a, b: {"scale_in_errors": [float(v) for v in ((E(a) - E(b)) / SD(b))[0:8]], "K": [float(v) for v in (E(a) - E(b))[16:24]],
                           "K_in_errors": [float(v) for v in ((E(a) - E(b)) / SD(b))[16:24]], "L_MeV": [float(1e3 * v) for v in (E(a) - E(b))[24:32]],
                           "largest_of_all_40_in_errors": float(np.max(np.abs((E(a) - E(b)) / SD(b))))}
        out["moves_against_the_record"] = {w: mv(R["main_%s" % w], rec["eps_%s" % w]) for w in ND.WNAME}
        out["moves_of_the_controls_against_main_n2.0"] = {n: mv(R["%s_n2.0" % n], m) for n in ("control", "no_split")}
        out["moves_of_main_against_off_gen_n2.0"] = mv(m, R["off_gen_n2.0"])
        og = mv(R["off_gen_n2.0"], R["off_n2.0"])
        out["moves_of_off_gen_against_off_n2.0"] = og
        T["PD10"] = {"largest_of_all_40_in_errors": og["largest_of_all_40_in_errors"], "chi2_off_gen": R["off_gen_n2.0"]["chi2"], "chi2_off": R["off_n2.0"]["chi2"],
                     "hit": bool(og["largest_of_all_40_in_errors"] < 0.05)}
        for w, v in out["moves_against_the_record"].items():
            log("main %-6s minus the record: scale [errors] %s | K %s | L [MeV] %s | largest of the 40: %.2f errors"
                % (w, fmt(v["scale_in_errors"], "%+.2f"), fmt(v["K"], "%+.4f"), fmt(v["L_MeV"], "%+.2f"), v["largest_of_all_40_in_errors"]))
        for n, v in out["moves_of_the_controls_against_main_n2.0"].items():
            log("%-8s minus main (n2.0): scale [errors] %s | K %s | L [MeV] %s | largest of the 40: %.2f errors"
                % (n, fmt(v["scale_in_errors"], "%+.2f"), fmt(v["K"], "%+.4f"), fmt(v["L_MeV"], "%+.2f"), v["largest_of_all_40_in_errors"]))
        log("tests: " + json.dumps(T))
    out["wall_s"] = time.time() - t0
    dump(out, "nt_data")
    log("done %.0f s" % (time.time() - t0))


# ------------------------------------------------------------------------------------------------ ten points
def stage_ten():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    import fd_tenpoints as FT
    W = FT.W
    out = {"label": "probe; the ten points of dc_width.py on the written-in model; data readings are not results", "smoke": SMOKE, "model": {}}
    stored = json.load(open(os.path.join(M.FD, "fd_tenpoints.json"), encoding="utf-8"))
    dpts = stored["data"]["points"]
    edges = [np.array(list(e) + [np.inf]) for e in stored["data"]["edges"]]
    Rd, Ed = np.array([p["R"] for p in dpts]), np.array([p["R_error"] for p in dpts])
    done, eone = stored["data"]["one_parameter"]["r_p_cm"], stored["data"]["one_parameter"]["r_p_error_cm"]
    out["data"] = {"points": dpts, "one_parameter": stored["data"]["one_parameter"]}
    maps = M.load_map()
    chain = M.build_chain("J", maps)
    wgt = chain.w.cpu().numpy()
    grp = (np.arange(chain.n) % FT.NGR).astype(np.int64)
    x0 = T64(np.load(os.path.join(DS, "ds_apply_fields%s.npz" % TAG))["eps_n2p0"])
    plan = [("no split, fields of record", M.MAIN, False, x0), ("main, fields of record", M.MAIN, True, x0), ("control, fields of record", M.CONTROL, True, x0)]
    own = os.path.join(HERE, "nt_fields%s.npz" % TAG)
    if os.path.exists(own):
        z = np.load(own)
        plan += [("main, its own solution", M.MAIN, True, T64(z["main_n2p0"])), ("control, its own solution", M.CONTROL, True, T64(z["control_n2p0"]))]
    for name, mode, split, x in plan:
        chain.mode = mode
        chain.set_split(split)
        m, wp, outer = FT.model_pairs(chain, x)
        pts = FT.measure_w(m, wgt, wp, outer, grp, None, edges)
        f = W.fits(pts)
        Rm, Em = np.array([p["R"] for p in pts]), np.array([p["R_error"] for p in pts])
        pull = (Rd - Rm) / np.sqrt(Ed ** 2 + Em ** 2)
        one = f["one_parameter"]
        out["model"][name] = {"points": pts, "fits": f, "chi2_data_against_model": float(np.sum(pull ** 2)), "chi2_inner_class": float(np.sum(pull[:FT.NW] ** 2)),
                              "chi2_outer_class": float(np.sum(pull[FT.NW:] ** 2)), "pulls": [float(v) for v in pull],
                              "data_over_model": done / one["r_p_cm"], "data_over_model_error": (done / one["r_p_cm"]) * math.hypot(eone / done, one["r_p_error_cm"] / one["r_p_cm"])}
        log("%-28s: one lever arm %.3f +- %.3f cm ; data's ten points against the model's: chi2 %.1f (inner %.1f, outer %.1f) ; data / model %.3f +- %.3f   (%.0f s)"
            % (name, one["r_p_cm"], one["r_p_error_cm"], out["model"][name]["chi2_data_against_model"], out["model"][name]["chi2_inner_class"],
               out["model"][name]["chi2_outer_class"], out["model"][name]["data_over_model"], out["model"][name]["data_over_model_error"], time.time() - t0))
        log("      pulls: %s" % fmt(pull, "%+.2f"))
        del m, wp, outer
    log("data: one lever arm %.3f +- %.3f cm" % (done, eone))
    if not SMOKE:
        ref = np.array([p["R"] for p in stored["model"]["all"]["points"]])
        kt3 = float(np.max(np.abs(ref - np.array([p["R"] for p in out["model"]["no split, fields of record"]["points"]]))))
        out["KT3"] = {"largest_difference": kt3, "pass": bool(kt3 < 1e-9)}
        a, c = out["model"]["main, fields of record"], out["model"]["control, fields of record"]
        rp = a["fits"]["one_parameter"]["r_p_cm"]
        out["predictions"] = {"PT5": {"lever_arm_cm": rp, "hit": bool(11.5 <= rp <= 12.0)},
                              "PT6": {"chi2_main": a["chi2_data_against_model"], "chi2_control": c["chi2_data_against_model"],
                                      "hit": bool(22.0 <= a["chi2_data_against_model"] <= 34.0 and a["chi2_data_against_model"] < c["chi2_data_against_model"])}}
        log("KT3: %.1e -> %s ; predictions: %s" % (kt3, kt3 < 1e-9, json.dumps(out["predictions"])))
    out["wall_s"] = time.time() - t0
    dump(out, "nt_ten")


if __name__ == "__main__":
    {"ka": stage_ka, "closed": stage_closed, "data": stage_data, "ten": stage_ten}[STAGE]()
