import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_encoder.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    out = encode_pairs(enc, reco, m0)
    rec_1 = residual_stats(reco["pt1"], truth["pt1"])
    rec_2 = residual_stats(reco["pt2"], truth["pt2"])
    enc_1 = residual_stats(out["pt1"], truth["pt1"])
    enc_2 = residual_stats(out["pt2"], truth["pt2"])
    rms_before = 0.5 * (rec_1[0] + rec_2[0])
    rms_after = 0.5 * (enc_1[0] + enc_2[0])
    print(f"  per-muon pT residual rms   before {rms_before*100:6.3f}%   "
          f"after {rms_after*100:6.3f}%   ratio {rms_after/rms_before:.3f}")
    print(f"  bias  before {(0.5*(rec_1[1]+rec_2[1]))*100:+6.3f}%   "
          f"after {(0.5*(enc_1[1]+enc_2[1]))*100:+6.3f}%")
    m_after = dimuon_mass(out["pt1"], out["eta1"], out["phi1"],
                          out["pt2"], out["eta2"], out["phi2"])
    print(f"  encoded mass: median {np.median(m_after):.6f} GeV  "
          f"(target {m0:.6f}, rel {np.median(m_after)/m0-1:+.2e})")
    result["T1_closure"] = {
        "n_events": int(n), "prior_muons": enc.n_prior,
        "rms_before": rms_before, "rms_after": rms_after,
        "ratio": rms_after / rms_before,
        "bias_before": 0.5 * (rec_1[1] + rec_2[1]),
        "bias_after": 0.5 * (enc_1[1] + enc_2[1]),
        "verdict": "PASS" if rms_after < rms_before else "FAIL",
    }''',
'''    rec_1 = residual_stats(reco["pt1"], truth["pt1"])
    rec_2 = residual_stats(reco["pt2"], truth["pt2"])
    rms_before = 0.5 * (rec_1[0] + rec_2[0])
    bias_before = 0.5 * (rec_1[1] + rec_2[1])
    print(f"  reco only            rms {rms_before*100:6.3f}%  "
          f"bias {bias_before*100:+6.3f}%")
    t1 = {"n_events": int(n), "prior_muons": enc.n_prior,
          "rms_before": rms_before, "bias_before": bias_before}
    # CONTROL: mass projection alone (no Bayes step) vs projection + Bayes.
    # This is the experiment that separates the two contributions, which the
    # earlier single-run version could not do.
    for tag, use_bayes in (("projection_only", False), ("projection_bayes", True)):
        o = encode_pairs(enc, reco, m0, bayes=use_bayes)
        e1 = residual_stats(o["pt1"], truth["pt1"])
        e2 = residual_stats(o["pt2"], truth["pt2"])
        rms_after = 0.5 * (e1[0] + e2[0])
        m_chk = dimuon_mass(o["pt1"], o["eta1"], o["phi1"],
                            o["pt2"], o["eta2"], o["phi2"])
        print(f"  {tag:18s} rms {rms_after*100:6.3f}%  "
              f"bias {0.5*(e1[1]+e2[1])*100:+6.3f}%  "
              f"ratio {rms_after/rms_before:5.3f}  "
              f"max|m/m0-1| {np.max(np.abs(m_chk/m0-1)):.2e}")
        t1[tag] = {"rms_after": rms_after,
                   "ratio": rms_after / rms_before,
                   "bias_after": 0.5 * (e1[1] + e2[1]),
                   "max_mass_deviation": float(np.max(np.abs(m_chk / m0 - 1.0))),
                   "verdict": "PASS" if rms_after < rms_before else "FAIL"}
        if use_bayes:
            m_after = m_chk
            out = o
    result["T1_closure"] = t1
    print("  (theory for a common-scale mass constraint: rms -> rms/sqrt(2) = "
          f"{rms_before/np.sqrt(2)*100:.3f}%)")''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: T1 with projection-only control")
