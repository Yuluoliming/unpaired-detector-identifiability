# Diagnostic: dQ/dd of the high class with membership (cell, class, window) held at the baseline vs allowed to migrate.
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "run_cc.py"), encoding="utf-8").read().split("# ---------------------------------------------------------------- known answer KC1")[0]
exec(compile(src, "run_cc_head", "exec"))
import json
W0 = make_world(); Wp = make_world(H); Wm = make_world(-H)
out = {}
for P in (30.0, 25.0):
    r_mig = (reads(Wp, P)[0] - reads(Wm, P)[0]) / (2 * H)
    # fixed membership: baseline selection, shifted u
    c = G.cell_of(W0["ptp"], S["eta_p"], W0["ptn"], S["eta_n"]); ci = np.full(c.shape, -1)
    for cc, i in CELLMAP.items(): ci[c == cc] = i
    ci = np.where((W0["m"] >= 81) & (W0["m"] < 101), ci, -1)
    hi = CC.pair_class(W0["ptp"], W0["ptn"], P)
    res = []
    for W in (Wp, Wm):
        u = 1 / W["ptp"] - 1 / W["ptn"]
        cs = CC.charge_sums(u, ci, hi, W["w"], 5)[:, :, 0, :]
        mu = CC.mean_var(cs)[0]
        res.append(mu)
    r_fix = (res[0] - res[1]) / (2 * H)
    out[str(P)] = {"A_migrating": r_mig[:, 0].tolist(), "A_fixed_membership": r_fix[:, 0].tolist(), "B_migrating": r_mig[:, 1].tolist(), "B_fixed_membership": r_fix[:, 1].tolist(), "2/45": 2 / 45}
    print(P, "A mig", np.round(r_mig[:, 0], 5), "A fixed", np.round(r_fix[:, 0], 5), "\n   B mig", np.round(r_mig[:, 1], 5), "B fixed", np.round(r_fix[:, 1], 5))
json.dump(out, open(os.path.join(HERE, "diag_migration.json"), "w"), indent=1)
