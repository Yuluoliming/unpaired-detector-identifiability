

    # ---------------- original-22 survival ----------------
    k5_22 = [e for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT]
    surv = {"n_original": len(k5_22), "by_variant": {}}
    for vname in (core + [v for v in ("filter_fsr", "both_fsr", "bootstrap",
                                      "filter_all_bootstrap")
                          if v in records_by_variant]):
        byk = {bkey(r): r for r in records_by_variant[vname]}
        still_meas, still_ge3, lost = 0, 0, []
        for e in k5_22:
            r = byk.get((e["state"], e["side"], e["cell"], e["model"], e["quantity"]))
            if r is None or not counted(r):
                lost.append({"state": e["state"], "side": e["side"], "cell": e["cell"],
                             "model": e["model"], "quantity": e["quantity"],
                             "t4c_pull": e["pull"],
                             "reason": (r or {}).get("reason") or "not evaluated"})
                continue
            still_meas += 1
            if abs(r["pull"]) >= PULL_LIMIT:
                still_ge3 += 1
        surv["by_variant"][vname] = {
            "n_original_measured": still_meas,
            "n_original_still_abs_pull_ge_3": still_ge3,
            "n_original_lost_unmeasured": len(lost),
            "lost_entries": lost}
    out["original_22_survival"] = surv

    # ---------------- rule/step degeneracies under change 1 ----------------
    unm = []
    for st in states:
        for side in SIDES:
            for ie, ip in CELLS:
                neff_cut = blocks[(st, side, "all")][(ie, ip)]["ws"]["n_eff"]
                neff_raw = blocks[(st, side, "none")][(ie, ip)]["ws"]["n_eff"]
                if neff_raw >= K.N_EFF_MIN > neff_cut:
                    unm.append({"state": st, "side": side,
                                "cell": R._cell_label(ie, ip),
                                "n_eff_no_cut": float(neff_raw),
                                "n_eff_with_storage_cut": float(neff_cut)})
    out["cells_lost_to_storage_cut"] = unm
    out["n_cells_lost_to_storage_cut"] = len(unm)
    if unm:
        out["notes"].append(
            "%d reference cell(s) fall below the n_eff>=200 gate once the K4 storage cut is "
            "applied: their pulls become unmeasurable (gated, not consistent)." % len(unm))

    deg = []
    for st in states:
        for side in SIDES:
            for ie, ip in CELLS:
                for model in MODELS:
                    f = fits_ref[(st, side, "all", ie, ip, model)]
                    if f.get("degenerate"):
                        deg.append({"state": st, "side": side,
                                    "cell": R._cell_label(ie, ip), "model": model,
                                    "n_eff": f.get("n_eff"), "error": f.get("error")})
    out["degenerate_reference_fits_with_storage_cut"] = deg
    out["n_degenerate_reference_fits_with_storage_cut"] = len(deg)
    if deg:
        out["notes"].append(
            "%d reference fit(s) with the storage cut are flagged degenerate by the "
            "unchanged T4c degeneracy screen." % len(deg))

    lowstat = []
    for st in states:
        for side in SIDES:
            for ie, ip in CELLS:
                fn = fits_ref[(st, side, "none", ie, ip, "modelA")]
                fa = fits_ref[(st, side, "all", ie, ip, "modelA")]
                if (fn.get("fit_method") or "").startswith("t4_") and \
                        (fa.get("fit_method") or "").startswith("anchor_copy"):
                    lowstat.append({"state": st, "side": side,
                                    "cell": R._cell_label(ie, ip),
                                    "sum_w_no_cut": fn.get("sum_w"),
                                    "sum_w_with_cut": fa.get("sum_w")})
    out["ref_lowstat_switch_cells_with_storage_cut"] = lowstat
    if lowstat:
        out["notes"].append(
            "%d reference cell(s) switch to the G4 low-statistics fit copy (sum_w<500) "
            "under the storage cut; this is the pre-existing G4 switch, reported not "
            "adjusted." % len(lowstat))

    # ---------------- compact entry table ----------------
    table = {}
    for vname, recs in records_by_variant.items():
        for r in recs:
            k = bkey(r)
            e = table.get(k)
            if e is None:
                e = {kk: r[kk] for kk in ("state", "side", "cell", "ieta", "ipt",
                                          "model", "quantity")}
                e["variants"] = {}
                table[k] = e
            e["variants"][vname] = {
                "pull": r.get("pull"), "status": r.get("status"),
                "reason": r.get("reason"),
                "x_ref": r.get("x_ref"), "x_bias": r.get("x_bias"),
                "err_ref": r.get("err_ref"), "err_bias": r.get("err_bias"),
                "err_bias_used": r.get("err_bias_used"),
                "neff_factor": r.get("neff_factor"),
                "n_eff_ref": r.get("n_eff_ref"), "n_eff_bias": r.get("n_eff_bias"),
            }
            if r.get("bootstrap"):
                e["variants"][vname]["bootstrap"] = r["bootstrap"]
    out["entries"] = [table[k] for k in sorted(table)]

    # ---------------- headline ----------------
    def hcount(vname, scope):
        if vname not in out["variants"]:
            return None
        return out["variants"][vname]["by_scope"][scope]["n_abs_pull_ge_3"]

    out["headline"] = {
        "question": ("T4c K5-2 reported 22 |pull|>=3 entries (J/psi 16/40, psi(2S) 6/64, "
                     "Upsilon(1S) 0/92). Counts below recompute the same comparison under "
                     "the two candidate explanations."),
        "n_tests_reference": n_tests_scope,
        "expected_count_reference": {
            s: float(P_TWO_SIDED_3SIGMA * n) for s, n in n_tests_scope.items()},
        "original_t4c_k5": {
            "n_measured": len(k5_entries), "n_abs_pull_ge_3": n_ge3_k5},
        "counts": {
            "baseline_rerun": {s: hcount("baseline", s) for s in SCOPES},
            "change_1_only_filter": {s: hcount("filter_all", s) for s in SCOPES},
            "change_1_only_filter_fsr_literal": {s: hcount("filter_fsr", s) for s in SCOPES},
            "change_2_only_neff": {s: hcount("neff", s) for s in SCOPES},
            "change_1_and_2_neff": {s: hcount("both_all", s) for s in SCOPES},
            "change_1_and_2_neff_fsr_literal": {s: hcount("both_fsr", s) for s in SCOPES},
            "change_2_only_bootstrap": {s: hcount("bootstrap", s) for s in SCOPES},
            "change_1_and_2_bootstrap": {s: hcount("filter_all_bootstrap", s) for s in SCOPES},
        },
        "n_measured_by_variant": {v: out["variants"][v]["n_measured"]
                                  for v in out["variants"]},
        "primary_scope": "jpsi_psi2s",
        "note": ("Counts are not directly comparable across variants when n_measured "
                 "changes; see common_measured_set for the like-for-like counts and "
                 "original_22_survival for what happens to the original 22 entries."),
    }

    out["runtime_s"] = round(time.time() - t0, 1)
    write_json(out_path, out)
    log("wrote %s (%.1f s)" % (out_path, time.time() - t0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=",".join(STATE_ORDER))
    ap.add_argument("--reps", type=int, default=N_BOOT)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--test-cells", default=None,
                    help="comma separated cell labels, bootstrap only (testing)")
    args = ap.parse_args(argv)
    states = [s for s in args.states.split(",") if s]
    test_cells = ([c for c in args.test_cells.split(",") if c]
                  if args.test_cells else None)
    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(ROOT, out_path)
    run(states, args.reps, out_path, test_cells=test_cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
