

# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def run(states, reps, out_path, test_cells=None):
    t0 = time.time()
    out = {
        "task": ("T8a U1: recheck of the T4c K5-2 biased-vs-unbiased peak pulls under "
                 "(1) reference-side K4 storage selection and (2) N_eff weighted-variance "
                 "error / weighted bootstrap. Report only; nothing is changed."),
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_u1_k5_recheck.py",
        "generated_at_utc": K.utcnow_iso(),
        "report_only": True,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "root": ROOT,
            "seed_bootstrap": SEED_BOOT,
            "n_bootstrap_reps": reps,
        },
        "method": {
            "pipeline": ("T4c cache arrays from t4c_k6_run.prepare_side: smear "
                         "(otus_fastsim.api.sample, stub cut B, seed 20261106) of the prior "
                         "muons; cells = RECO abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2) "
                         "clipped to the T4c/G4 grid (the K5-2 convention keeps out-of-grid "
                         "events in the edge cells, exactly like T4c)"),
            "fit": ("t4c_k6_common.fit_w unchanged: modelA = t4_anchorfit.fit_hist "
                    "(Gaussian + quadratic background), modelB = Gaussian + linear "
                    "background; n_eff>=200 gate; sum(w)<500 low-statistics copies; the "
                    "T4c degeneracy screen (sigma bounds, mu at window edge, sigma vs "
                    "weighted sigma68) is kept as is"),
            "pull": "(x_bias - x_ref)/sqrt(err_bias^2 + err_ref^2), x = mu or sigma",
            "change_1_storage_selection": {
                "definition": ("code/t4c_onia_bias_gen.cc: both final muons pT>2.5 GeV, "
                               "|eta|<2.5, applied at generation (generator-level muons)"),
                "implementation": ("applied to the generator-level muon columns (pt1, eta1, "
                                   "pt2, eta2) of the unbiased prior npz before smearing; "
                                   "the cached smeared arrays are row-aligned with the "
                                   "priors, so masking rows is identical to masking before "
                                   "smearing"),
                "biased_side_check": "the same mask removes 0 rows from the biased products",
                "scope_modes": REF_MASK_MODES,
            },
            "change_2_error": {
                "neff": ("err_bias -> err_bias * sqrt(sum_w2/sum_w) over the fit window = "
                         "err_bias * sqrt(sum_w / n_eff), i.e. the error of a weighted "
                         "histogram with N_eff=(sum w)^2/sum w^2 effective entries instead "
                         "of sum w weighted rows"),
                "bootstrap": ("event-level weighted bootstrap of the biased side: each event "
                              "multiplied by a Poisson(1) multiplier (reproduces the "
                              "sqrt(sum w^2) variance of a weighted histogram), 200 "
                              "resamples, RNG seed 20261107 with a per-cell SeedSequence; "
                              "std(ddof=1) of the refitted mu/sigma over valid resamples"),
            },
            "expected_count_rule": ("0.27% x n_tests = 0.0026997960632602113 x n_tests "
                                    "(two-sided 3 sigma normal tail); n_tests is the number "
                                    "of measured pull entries in the stated scope"),
            "limits": ("descriptive only: no rule, window, gate or bias parameter is "
                       "modified; the T4c K5 JSON is used only as a reproduction reference"),
        },
        "inputs": {"priors": {}, "t4c_k5_json": None, "cache": {}},
        "reproduction": {},
        "variants": {},
        "headline": {},
        "entries": [],
        "notes": [],
        "runtime_s": None,
    }

    # ---------------- load inputs ----------------
    sd = {}
    genmask = {}
    for st in states:
        for side in SIDES:
            for kind in ("ref", "biased"):
                key = (st, kind, side)
                s, meta = load_cached(st, kind, side)
                m, info = prior_gen_columns(st, kind, side)
                if s["m_reco"].size != m.size:
                    raise ValueError("row mismatch %s: cache %d vs prior %d"
                                     % (key, s["m_reco"].size, m.size))
                sd[key] = s
                genmask[key] = m
                out["inputs"]["priors"]["%s_%s_%s" % (st, kind, side)] = info
                out["inputs"]["cache"]["%s_%s_%s" % (st, kind, side)] = verify_cache_meta(
                    meta, st, kind, side)
                if kind == "biased" and info["n_storage_removed"] != 0:
                    out["notes"].append(
                        "biased %s/%s has %d rows failing the K4 storage cut (unexpected)"
                        % (st, side, info["n_storage_removed"]))
    out["inputs"]["t4c_k5_json"] = {
        "path": os.path.relpath(K5_JSON, ROOT).replace(os.sep, "/"),
        "sha256": sha256(K5_JSON), "exists": os.path.isfile(K5_JSON)}
    k5 = K.read_json(K5_JSON)
    log("inputs loaded")

    # ---------------- reference blocks per mask mode + biased blocks ----------------
    log("building cell blocks ...")
    blocks = {}
    for st in states:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            for mode in REF_MASK_MODES:
                m = genmask[(st, "ref", side)]
                use = (mode == "all") or (mode == "fsr_only" and side == "FSR")
                blocks[(st, side, mode)] = cell_blocks(
                    sd[(st, "ref", side)], spec, m if use else None)
            blocks[(st, side, "biased")] = cell_blocks(sd[(st, "biased", side)], spec)
            log("  [%s/%s] blocks done" % (st, side))

    # ---------------- fits (cached per block variant) ----------------
    log("fitting reference variants ...")
    fits_ref = {}
    for st in states:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            for mode in REF_MASK_MODES:
                for ie, ip in CELLS:
                    for model in MODELS:
                        tag = "u1_%s_%s_%s_%s_%s" % (
                            st, side, R._cell_label(ie, ip), model, mode)
                        fits_ref[(st, side, mode, ie, ip, model)] = fit_block(
                            blocks[(st, side, mode)][(ie, ip)], spec, model, tag)
            log("  [%s/%s] reference fits done" % (st, side))
    log("fitting biased side ...")
    fits_bias = {}
    for st in states:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            for ie, ip in CELLS:
                for model in MODELS:
                    tag = "u1_%s_%s_%s_%s_biased" % (
                        st, side, R._cell_label(ie, ip), model)
                    fits_bias[(st, side, ie, ip, model)] = fit_block(
                        blocks[(st, side, "biased")][(ie, ip)], spec, model, tag)
            log("  [%s/%s] biased fits done" % (st, side))

    # ---------------- bootstrap of the biased side ----------------
    boot = {}
    boot_meta = {}
    if reps > 0:
        log("bootstrapping the biased side (%d reps) ..." % reps)
        st_id = {s: i for i, s in enumerate(STATE_ORDER)}
        side_id = {s: i for i, s in enumerate(SIDES)}
        for st in states:
            spec = K.REF_STATES[st]["region"]
            for side in SIDES:
                sdb = sd[(st, "biased", side)]
                cmap = R.cell_index_map(sdb)
                for c, (ie, ip) in enumerate(CELLS):
                    if test_cells is not None and R._cell_label(ie, ip) not in test_cells:
                        continue
                    need = any(fits_bias[(st, side, ie, ip, m)].get("converged")
                               for m in MODELS)
                    if not need:
                        continue
                    ss = np.random.SeedSequence([SEED_BOOT, st_id[st], side_id[side],
                                                 100 * ie + ip])
                    acc, bmeta = bootstrap_errors(sdb, cmap[c], spec, reps, ss)
                    boot[(st, side, ie, ip)] = acc
                    boot_meta[(st, side, ie, ip)] = bmeta
                log("  [%s/%s] bootstrap done" % (st, side))
    out["bootstrap_meta"] = {
        "n_cells_bootstrapped": len(boot),
        "cells": {"%s/%s/%s" % (st, side, R._cell_label(ie, ip)): m
                  for (st, side, ie, ip), m in sorted(boot_meta.items())}}
