# -*- coding: utf-8 -*-
"""Granularity of the model and of the data, in units of the fit's error (sqrt of the diagonal of V_tot).

The model is a finite set of entries, so its statistics are step functions of the parameters: an entry that
crosses an edge of the mass window changes the three statistics of its bin by a finite amount.  This probe
measures, on the copy of studies/G3 (argument 1) and with the second reference model of that run:

 A  theory, one entry: for every used bin and both window edges, the change of the three statistics when one
    entry of average weight is added at the edge, carried to the parameters with G = (J^T C^-1 J + P^-1)^-1 J^T C^-1.
 B  scan: along each parameter, points h apart (h in units of the error); the number of entries that change
    bin or leave the window per unit path, the part of the change of S that is not smooth carried to the
    parameters, its sum over stretches of length d (structure function) and the length d* where that sum
    equals d.  Below d* the model is noise to the iteration.
 C  data: the same one-entry change for a bin with the number of entries a data sample of this size has
    (the influence of one data event), next to the statistical error and the fluctuation of the model.

A probe: none of its numbers is a result.

usage: python -B granularity.py <copy of studies/G3> [n_steps] [h] [configuration K|S|D] [parameters, comma separated]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COPY = os.path.abspath(sys.argv[1])
N_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 150
H = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0e-4
CFG = sys.argv[4] if len(sys.argv) > 4 else "K"
ONLY = sys.argv[5].split(",") if len(sys.argv) > 5 else None
sys.path.insert(0, COPY)
sys.stdout.reconfigure(encoding="utf-8")

import g3  # noqa: E402

C, G, G3, GG = g3.C, g3.G, g3.G3, g3.GG
PARS = list(g3.PARS)


def q(v, digits=3):
    return float("{:.{}e}".format(float(v), digits))


def gain(cfg):
    J, Cm = cfg["J"], cfg["C"]
    CiJ = np.linalg.solve(Cm, J)
    K = np.linalg.inv(J.T @ CiJ + np.diag(1.0 / np.asarray(cfg["prior"]) ** 2))
    return K @ CiJ.T                                   # (12, statistics)


def offsets(cfg):
    off, o = {}, 0
    for res in cfg["which"]:
        off[res] = o
        o += 3 * int(np.sum(cfg["used"][res]))
    return off


def one_entry(sums, x_edge, weight):
    """Change of the three statistics of every bin when one entry (mass x_edge from the nominal, the bin's own
    mean charge quantity) of the given weight is added: (bins, 3)."""
    s = np.array(sums, dtype=np.float64)
    q1, q2 = s[:, 5] / s[:, 0], s[:, 6] / s[:, 0]
    add = np.stack([weight, weight * x_edge, weight * x_edge ** 2, weight * x_edge ** 3, weight * x_edge ** 4,
                    weight * q1, weight * q2, weight * x_edge * q1, weight * x_edge ** 2 * q1, np.ones_like(q1)], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return G3.stats_core(s + add)[0] - G3.stats_core(s)[0]


def part_a_c(cfg, ref2, Gm, err, off):
    f = G.fsh()
    rows = []
    for res in cfg["which"]:
        sums = GG.model_sums(ref2[res], np.zeros(12))
        used = np.asarray(cfg["used"][res], dtype=bool)
        idx = np.flatnonzero(used)
        win, m0 = f.RES[res]["win"], f.RES[res]["m"]
        expect = np.asarray(cfg["expect_" + res], dtype=np.float64)
        # the data-size bin: unit weights, as many entries as expected
        data_sums = np.array(sums, dtype=np.float64)
        scale = expect / data_sums[:, 0]
        data_sums[:, :9] *= scale[:, None]
        data_sums[:, 9] = expect
        for edge_name, edge in (("low", win[0]), ("high", win[1])):
            x = np.full(sums.shape[0], edge - m0)
            d_model = one_entry(sums, x, sums[:, 0] / sums[:, 9])
            d_data = one_entry(data_sums, x, np.ones(sums.shape[0]))
            for k, b in enumerate(idx):
                cols = slice(off[res] + 3 * k, off[res] + 3 * k + 3)
                jm = (Gm[:, cols] @ d_model[b]) / err
                jd = (Gm[:, cols] @ d_data[b]) / err
                rows.append({"res": res, "bin": int(b), "edge": edge_name, "entries_model": float(sums[b, 9]), "entries_data": float(expect[b]),
                             "model": jm, "data": jd})
    jm = np.array([r["model"] for r in rows])
    jd = np.array([r["data"] for r in rows])
    big = np.max(np.abs(jm), axis=1)
    order = np.argsort(-big)
    out = {"n_bins_times_edges": len(rows),
           "model_one_entry_largest_component": {"median": q(np.median(big)), "p90": q(np.percentile(big, 90)), "max": q(big.max())},
           "model_one_entry_per_parameter_max": {p: q(np.max(np.abs(jm[:, i]))) for i, p in enumerate(PARS)},
           "model_one_entry_per_parameter_median": {p: q(np.median(np.abs(jm[:, i]))) for i, p in enumerate(PARS)},
           "model_five_largest": [{"res": rows[i]["res"], "bin": rows[i]["bin"], "edge": rows[i]["edge"], "entries_model": rows[i]["entries_model"],
                                   "parameter": PARS[int(np.argmax(np.abs(jm[i])))], "jump": q(big[i])} for i in order[:5]],
           "data_one_event_largest_component": {"median": q(np.median(np.max(np.abs(jd), axis=1))), "p90": q(np.percentile(np.max(np.abs(jd), axis=1), 90)),
                                                "max": q(np.max(np.abs(jd)))},
           "data_one_event_per_parameter_max": {p: q(np.max(np.abs(jd[:, i]))) for i, p in enumerate(PARS)},
           "entries_model_per_bin": {res: {"min": float(min(r["entries_model"] for r in rows if r["res"] == res)),
                                           "median": float(np.median([r["entries_model"] for r in rows if r["res"] == res]))} for res in cfg["which"]},
           "entries_data_per_bin": {res: {"min": q(min(r["entries_data"] for r in rows if r["res"] == res)),
                                          "median": q(np.median([r["entries_data"] for r in rows if r["res"] == res]))} for res in cfg["which"]}}
    return out


def scan(cfg, ref2, Gm, err, direction):
    used, which = cfg["used"], cfg["which"]
    S_list, n_list = [], []
    for k in range(N_STEPS + 1):
        t = np.zeros(12)
        t[direction] = k * H * err[direction]
        sums = {res: GG.model_sums(ref2[res], t) for res in which}
        with np.errstate(divide="ignore", invalid="ignore"):
            S_list.append(G.flat({res: G3.stats3(res, sums[res])[0] for res in which}, used))
        n_list.append(np.concatenate([sums[res][:, 9] for res in which]))
    S, n = np.array(S_list), np.array(n_list)
    dS, dn = np.diff(S, axis=0), np.diff(n, axis=0)
    rough = dS - np.median(dS, axis=0)[None, :]
    j = (rough @ Gm.T) / err[None, :]                  # (steps, 12): the part that is not smooth, in errors
    changes = np.abs(dn).sum(axis=1)                   # one crossing of a window edge changes one bin by one
    return j, changes


def structure(js):
    """js: list of (steps, 12).  For stretches of m steps: rms over stretches and scans of the largest component
    of the summed rough part.  Returns {m: value}."""
    out = {}
    m = 1
    while m <= N_STEPS // 2:
        vals = []
        for j in js:
            c = np.cumsum(np.vstack([np.zeros((1, 12)), j]), axis=0)
            net = c[m:] - c[:-m]
            vals.append(np.max(np.abs(net), axis=1))
        out[m] = float(np.sqrt(np.mean(np.concatenate(vals) ** 2)))
        m *= 2
    return out


def main():
    t0 = time.time()
    ctx = g3.context()
    cfg = g3.load_cfg(CFG)
    print("keys of the configuration:", sorted(k for k in cfg.keys()))
    ref2 = g3.ref_models("ref2", ctx)
    Gm, err, off = gain(cfg), np.asarray(cfg["err"], dtype=np.float64), offsets(cfg)
    out = {"configuration": CFG, "n_d": cfg["n_d"], "n_steps": N_STEPS, "h_in_errors": H, "error": {p: q(e) for p, e in zip(PARS, err)}}
    for key in ("V_stat", "V_m", "V_tot"):
        if key in cfg:
            out["sqrt_" + key + "_over_error"] = {p: q(v, 2) for p, v in zip(PARS, np.sqrt(np.diag(cfg[key])) / err)}
    out["one_entry"] = part_a_c(cfg, ref2, Gm, err, off)
    print("A/C", json.dumps(out["one_entry"], ensure_ascii=False))
    js, per_dir = [], {}
    for d, p in enumerate(PARS):
        if ONLY is not None and p not in ONLY:
            continue
        t1 = time.time()
        j, changes = scan(cfg, ref2, Gm, err, d)
        js.append(j)
        big = np.max(np.abs(j), axis=1)
        hit = changes > 0
        per_dir[p] = {"crossings_per_error": q(changes.sum() / (N_STEPS * H)), "steps_with_a_crossing": int(hit.sum()),
                      "rough_part_per_step_with_a_crossing": {"median": q(np.median(big[hit])) if hit.any() else None, "max": q(big.max())},
                      "rough_part_in_steps_without_a_crossing_max": q(big[~hit].max()) if (~hit).any() else None,
                      "d_star_random_walk": q(np.mean(np.sum(j * j, axis=1)) / H),
                      "seconds": round(time.time() - t1, 1)}
        print(p, json.dumps(per_dir[p], ensure_ascii=False))
    sf = structure(js)
    lengths = np.array([m * H for m in sf])
    values = np.array([sf[m] for m in sf])
    # d*: where the structure function equals the length (log-log interpolation; extrapolated with the square-root law if below the first point)
    ratio = values / lengths
    if np.all(ratio < 1.0):
        d_star, how = values[0] ** 2 / lengths[0], "below the smallest stretch: square-root law from the smallest stretch"
    elif np.all(ratio > 1.0):
        d_star, how = values[-1] ** 2 / lengths[-1], "above the largest stretch: square-root law from the largest stretch"
    else:
        i = int(np.flatnonzero(ratio < 1.0)[0])
        a, b = np.log(ratio[i - 1]), np.log(ratio[i])
        d_star, how = float(np.exp(np.log(lengths[i - 1]) + (np.log(lengths[i]) - np.log(lengths[i - 1])) * a / (a - b))), "interpolated"
    out["scan"] = per_dir
    out["structure_function"] = {"length_in_errors": [q(v) for v in lengths], "rms_of_the_summed_rough_part": [q(v) for v in values]}
    out["d_star_in_errors"] = q(d_star)
    out["d_star_how"] = how
    out["seconds"] = round(time.time() - t0, 1)
    print("structure", json.dumps(out["structure_function"]))
    print("d_star", out["d_star_in_errors"], how)
    with open(os.path.join(HERE, "granularity{}.json".format("" if CFG == "K" and ONLY is None else "_" + CFG + ("" if ONLY is None else "_part"))), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
