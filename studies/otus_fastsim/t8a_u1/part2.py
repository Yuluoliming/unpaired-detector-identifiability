

# --------------------------------------------------------------------------- #
# biased-side weighted bootstrap (event-level, Poisson(1) multipliers)
# --------------------------------------------------------------------------- #
def bootstrap_errors(sd, idx, spec, reps, seed_seq):
    """std of mu/sigma over 'reps' weighted bootstrap refits of one cell."""
    rng = np.random.default_rng(seed_seq)
    v = sd["m_reco"][idx]
    w = sd["w"][idx]
    n = int(idx.size)
    acc = {m: {"mu": [], "sigma": [], "n_invalid": 0, "n_degenerate": 0}
           for m in MODELS}
    if n == 0:
        return acc, {"n_events": 0, "n_reps": reps}
    for _r in range(reps):
        mult = rng.poisson(1.0, size=n).astype(np.float64)
        h, sw2 = K.hist_w(v, w * mult, spec)
        ws = K.window_stats(h, sw2, spec)
        for m in MODELS:
            f = K.fit_w(h, spec, m, "bootstrap", ws)
            if f.get("converged") and not f.get("degenerate"):
                acc[m]["mu"].append(float(f["mu"]))
                acc[m]["sigma"].append(float(f["sigma"]))
            elif f.get("degenerate"):
                acc[m]["n_degenerate"] += 1
            else:
                acc[m]["n_invalid"] += 1
    return acc, {"n_events": n, "n_reps": reps}


def summarize_bootstrap(acc, m):
    a = acc.get(m) or {}
    out = {"n_valid": int(len(a.get("mu", []))),
           "n_degenerate": int(a.get("n_degenerate", 0)),
           "n_invalid": int(a.get("n_invalid", 0))}
    for key in ("mu", "sigma"):
        vals = np.asarray(a.get(key, []), dtype=np.float64)
        if vals.size >= 2:
            out[key + "_err"] = float(np.std(vals, ddof=1))
            out[key + "_mean"] = float(np.mean(vals))
        else:
            out[key + "_err"] = None
            out[key + "_mean"] = None
    return out


# --------------------------------------------------------------------------- #
# pulls
# --------------------------------------------------------------------------- #
def pull_entry(state, side, ie, ip, model, key, fr, fb, frag_b, err_override=None):
    """pull = (x_bias - x_ref)/hypot(err_ref, err_bias), T4c K5 convention."""
    rec = {"state": state, "side": side, "cell": R._cell_label(ie, ip),
           "ieta": int(ie), "ipt": int(ip), "model": model, "quantity": key,
           "ref_converged": bool(fr.get("converged")),
           "bias_converged": bool(fb.get("converged")),
           "ref_error": fr.get("error"), "bias_error": fb.get("error"),
           "n_eff_ref": frag_b.get("ws", {}).get("n_eff") if frag_b else None}
    if not (fr.get("converged") and fb.get("converged")):
        rec.update(pull=None, reason="fit not converged on one side",
                   status="unmeasured")
        return rec
    xr, xb = fr.get(key), fb.get(key)
    er, eb = fr.get(key + "_err"), fb.get(key + "_err")
    eb_used = eb if err_override is None else err_override.get(key + "_err")
    if xr is None or xb is None or er is None or eb is None:
        rec.update(pull=None, reason="missing parameter/error", status="unmeasured")
        return rec
    rec.update(x_ref=float(xr), x_bias=float(xb),
               err_ref=float(er), err_bias=float(eb))
    if eb_used is None or not np.isfinite(eb_used) or eb_used <= 0.0:
        rec.update(pull=None, reason="biased-side error unavailable",
                   status="unmeasured")
        return rec
    rec["err_bias_used"] = float(eb_used)
    den = math.hypot(float(er), float(eb_used))
    if not (den > 0.0):
        rec.update(pull=None, reason="zero combined error", status="unmeasured")
        return rec
    rec.update(pull=float((float(xb) - float(xr)) / den), status="measured")
    return rec


def counted(rec):
    return rec.get("pull") is not None


def ge3(rec):
    return rec.get("pull") is not None and abs(rec["pull"]) >= PULL_LIMIT


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def scope_filter(scope, rec):
    if scope == "all_states":
        return True
    if scope == "jpsi_psi2s":
        return rec["state"] in ("jpsi", "psi2s")
    if scope == "jpsi_psi2s_ipt0":
        return rec["state"] in ("jpsi", "psi2s") and rec["ipt"] == 0
    if scope == "jpsi_psi2s_ipt_le1":
        return rec["state"] in ("jpsi", "psi2s") and rec["ipt"] <= 1
    raise ValueError(scope)


SCOPES = ("all_states", "jpsi_psi2s", "jpsi_psi2s_ipt0", "jpsi_psi2s_ipt_le1")


def summarize(records, scope, n_tests_reference=None):
    sel = [r for r in records if scope_filter(scope, r)]
    measured = [r for r in sel if counted(r)]
    big = [r for r in measured if abs(r["pull"]) >= PULL_LIMIT]
    out = {
        "scope": scope,
        "n_entries": len(sel),
        "n_measured": len(measured),
        "n_abs_pull_ge_3": len(big),
        "frac_measured_abs_pull_ge_3": (float(len(big)) / len(measured)) if measured else None,
        "worst": [
            {"state": r["state"], "side": r["side"], "cell": r["cell"],
             "model": r["model"], "quantity": r["quantity"], "pull": r["pull"]}
            for r in sorted(measured, key=lambda x: -abs(x["pull"]))[:10]],
        "entries_abs_pull_ge_3": [
            {"state": r["state"], "side": r["side"], "cell": r["cell"],
             "model": r["model"], "quantity": r["quantity"], "pull": r["pull"]}
            for r in sorted(big, key=lambda x: -abs(x["pull"]))],
    }
    if n_tests_reference is not None:
        out["n_tests_reference"] = n_tests_reference
        out["expected_0.27pct_x_tests"] = float(P_TWO_SIDED_3SIGMA * n_tests_reference)
    return out
