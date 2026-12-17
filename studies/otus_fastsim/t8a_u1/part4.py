

    # ---------------- pulls for every variant ----------------
    records_by_variant = {}
    for vname, ref_mode, err_mode, _desc in VARIANTS:
        if err_mode == "bootstrap" and reps <= 0:
            continue
        recs = []
        for st in states:
            for side in SIDES:
                for ie, ip in CELLS:
                    frag_b = blocks[(st, side, "biased")][(ie, ip)]
                    frag_r = blocks[(st, side, ref_mode)][(ie, ip)]
                    for model in MODELS:
                        fr = fits_ref[(st, side, ref_mode, ie, ip, model)]
                        fb = fits_bias[(st, side, ie, ip, model)]
                        err_override = None
                        factor = None
                        if err_mode == "neff":
                            factor = neff_scale(frag_b["ws"])
                            if factor is not None:
                                err_override = {
                                    "mu_err": (fb.get("mu_err") * factor
                                               if fb.get("mu_err") is not None else None),
                                    "sigma_err": (fb.get("sigma_err") * factor
                                                  if fb.get("sigma_err") is not None else None),
                                }
                        elif err_mode == "bootstrap":
                            bidx = (st, side, ie, ip)
                            if bidx in boot:
                                err_override = summarize_bootstrap(boot[bidx], model)
                            else:
                                err_override = {"mu_err": None, "sigma_err": None,
                                                "n_valid": 0, "n_degenerate": 0,
                                                "n_invalid": 0,
                                                "reason": "no bootstrap for this cell"}
                        for key in ("mu", "sigma"):
                            rec = pull_entry(st, side, ie, ip, model, key, fr, fb,
                                             frag_b, err_override=err_override)
                            rec["variant"] = vname
                            rec["ref_mask"] = ref_mode
                            rec["err_mode"] = err_mode
                            rec["n_eff_ref"] = frag_r["ws"]["n_eff"]
                            rec["n_eff_bias"] = frag_b["ws"]["n_eff"]
                            if factor is not None:
                                rec["neff_factor"] = factor
                            if err_mode == "bootstrap" and err_override is not None:
                                rec["bootstrap"] = {
                                    "n_valid": err_override.get("n_valid"),
                                    "n_degenerate": err_override.get("n_degenerate"),
                                    "n_invalid": err_override.get("n_invalid"),
                                    "mu_err": err_override.get("mu_err"),
                                    "sigma_err": err_override.get("sigma_err")}
                            recs.append(rec)
        records_by_variant[vname] = recs
        log("variant %-22s n_measured=%d n_ge3=%d"
            % (vname, sum(1 for r in recs if counted(r)),
               sum(1 for r in recs if ge3(r))))

    # ---------------- baseline reproduction of the T4c K5 JSON ----------------
    k5_entries = []
    for st in states:
        pk = (k5.get("peaks") or {}).get(st) or {}
        if pk.get("status") != "ok":
            out["notes"].append("T4c K5 JSON has no ok peaks block for %s" % st)
            continue
        for side, srec in (pk.get("sides") or {}).items():
            for c in srec.get("cells") or []:
                for model in MODELS:
                    for key in ("mu", "sigma"):
                        pl = (((c.get("fits") or {}).get(model) or {}).get("pull") or {}).get(key) or {}
                        if pl.get("value") is None:
                            continue
                        k5_entries.append({
                            "state": st, "side": side, "cell": c.get("label"),
                            "model": model, "quantity": key, "pull": float(pl["value"]),
                            "x_ref": pl.get("x_unbiased"), "x_bias": pl.get("x_biased"),
                            "err_ref": pl.get("err_unbiased"), "err_bias": pl.get("err_biased")})
    base_entries = records_by_variant.get("baseline", [])
    bkey = lambda r: (r["state"], r["side"], r["cell"], r["model"], r["quantity"])
    base_by_key = {bkey(r): r for r in base_entries}
    diffs = []
    matched = 0
    for e in k5_entries:
        r = base_by_key.get((e["state"], e["side"], e["cell"], e["model"], e["quantity"]))
        if r is None or r.get("pull") is None:
            diffs.append({"entry": e, "status": "missing in rerun"})
            continue
        matched += 1
        d = abs(float(r["pull"]) - float(e["pull"]))
        if d > 1e-9:
            diffs.append({"entry": e, "status": "value_mismatch",
                          "rerun_pull": r["pull"], "abs_diff": d})
    n_ge3_k5 = sum(1 for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT)
    n_ge3_base = sum(1 for r in base_entries if ge3(r))

    def st_count(entries, st_, ge_only=False):
        return sum(1 for e in entries
                   if e["state"] == st_ and (not ge_only or abs(e["pull"]) >= PULL_LIMIT))

    out["reproduction"] = {
        "reference": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json -> verdict.n_peaks_abs_pull_ge_3 and "
                      "peaks.<state>.sides.<side>.cells[].fits.<model>.pull.<quantity>.value"),
        "t4c_k5_n_measured": len(k5_entries),
        "t4c_k5_n_abs_pull_ge_3": n_ge3_k5,
        "t4c_k5_n_by_state": {st: {"n_measured": st_count(k5_entries, st),
                                    "n_abs_pull_ge_3": st_count(k5_entries, st, True)}
                              for st in states},
        "rerun_baseline_n_measured": sum(1 for r in base_entries if counted(r)),
        "rerun_baseline_n_abs_pull_ge_3": n_ge3_base,
        "rerun_baseline_n_by_state": {
            st: {"n_measured": sum(1 for r in base_entries
                                   if r["state"] == st and counted(r)),
                 "n_abs_pull_ge_3": sum(1 for r in base_entries
                                        if r["state"] == st and ge3(r))}
            for st in states},
        "n_entries_matched": matched,
        "max_abs_pull_diff": max(
            (abs(float(base_by_key[(e["state"], e["side"], e["cell"], e["model"],
                                    e["quantity"])]["pull"]) - float(e["pull"]))
             for e in k5_entries
             if base_by_key.get((e["state"], e["side"], e["cell"], e["model"],
                                 e["quantity"]), {}).get("pull") is not None),
            default=None),
        "n_mismatches": len(diffs),
        "mismatches": diffs[:40],
        "reproduced": bool(len(diffs) == 0 and matched == len(k5_entries)
                           and n_ge3_base == n_ge3_k5),
    }
    log("reproduction: matched=%d/%d ge3=%d (T4c %d) mismatches=%d"
        % (matched, len(k5_entries), n_ge3_base, n_ge3_k5, len(diffs)))

    # ---------------- variant summaries ----------------
    def ipt_of(label):
        return CELL_BY_LABEL.get(label, (0, 9))[1]

    n_tests_scope = {
        "all_states": len(k5_entries),
        "jpsi_psi2s": sum(1 for e in k5_entries if e["state"] in ("jpsi", "psi2s")),
        "jpsi_psi2s_ipt0": sum(1 for e in k5_entries
                               if e["state"] in ("jpsi", "psi2s") and ipt_of(e["cell"]) == 0),
        "jpsi_psi2s_ipt_le1": sum(1 for e in k5_entries
                                  if e["state"] in ("jpsi", "psi2s")
                                  and ipt_of(e["cell"]) <= 1),
    }
    for vname, ref_mode, err_mode, desc in VARIANTS:
        if vname not in records_by_variant:
            continue
        recs = records_by_variant[vname]
        v = {"definition": desc, "ref_mask_mode": ref_mode, "err_mode": err_mode,
             "ref_mask_definition": REF_MASK_MODES[ref_mode],
             "err_definition": ERR_MODES[err_mode],
             "by_scope": {}, "n_measured": sum(1 for r in recs if counted(r)),
             "n_abs_pull_ge_3": sum(1 for r in recs if ge3(r)),
             "n_by_state": {
                 st: {"n_measured": sum(1 for r in recs if r["state"] == st and counted(r)),
                      "n_abs_pull_ge_3": sum(1 for r in recs
                                             if r["state"] == st and ge3(r))}
                 for st in states}}
        for scope in SCOPES:
            v["by_scope"][scope] = summarize(recs, scope, n_tests_scope[scope])
        out["variants"][vname] = v

    # ---------------- common measured set (like-for-like) ----------------
    core = [v for v in ("baseline", "filter_all", "neff", "both_all")
            if v in records_by_variant]
    common_keys = None
    for vname in core:
        ks = {bkey(r) for r in records_by_variant[vname] if counted(r)}
        common_keys = ks if common_keys is None else (common_keys & ks)
    common_keys = common_keys or set()
    out["common_measured_set"] = {
        "variants": core, "n_entries": len(common_keys), "counts": {}, "by_scope": {}}
    for vname in core:
        recs = [r for r in records_by_variant[vname] if bkey(r) in common_keys]
        out["common_measured_set"]["counts"][vname] = {
            "n_measured": len(recs),
            "n_abs_pull_ge_3": sum(1 for r in recs if ge3(r))}
        for scope in SCOPES:
            s = summarize(recs, scope)
            out["common_measured_set"]["by_scope"].setdefault(scope, {})[vname] = {
                "n_measured": s["n_measured"], "n_abs_pull_ge_3": s["n_abs_pull_ge_3"]}
