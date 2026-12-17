import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py")
s = p.read_text(encoding="utf-8")
a = s.index("    sim = FastSimulator(str(CKPT)")
b = s.index("    return 0\n\n\nif __name__")
new = '''    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    reports = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        m0 = RESONANCES[region].mass
        edges = np.load(HISTS)[f"m_edges_{region}"]
        kin = load_kin(float(edges[0]), float(edges[-1]), cap=300_000)
        rng = np.random.default_rng(7)
        n = min(args.n, kin["pt1"].size)
        take = rng.choice(kin["pt1"].size, n, replace=False)
        obs = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                               kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
        eta1_cm = 0.5 * (kin["eta1"][take] - kin["eta2"][take])
        phi1_cm = wrap(kin["phi1"][take] - obs["phi"])
        mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                        eta1_cm, phi1_cm)
        t1, t2 = kin_from_muons(mu1), kin_from_muons(mu2)
        r = sim.dimuon(t1["pt"], t1["eta"], t1["phi"], kin["q1"][take],
                       t2["pt"], t2["eta"], t2["phi"], kin["q2"][take])
        reco = {"pt1": r["pt1"], "eta1": r["eta1"], "phi1": r["phi1"],
                "q1": kin["q1"][take],
                "pt2": r["pt2"], "eta2": r["eta2"], "phi2": r["phi2"],
                "q2": kin["q2"][take]}
        enc = BayesEncoder(str(CKPT), region=region)
        out = encode_kinfit(enc, reco, m0)
        rb = 0.5 * (residual_stats(reco["pt1"], t1["pt"])[0]
                    + residual_stats(reco["pt2"], t2["pt"])[0])
        ra = 0.5 * (residual_stats(out["pt1"], t1["pt"])[0]
                    + residual_stats(out["pt2"], t2["pt"])[0])
        bias_b = 0.5 * (residual_stats(reco["pt1"], t1["pt"])[1]
                        + residual_stats(reco["pt2"], t2["pt"])[1])
        bias_a = 0.5 * (residual_stats(out["pt1"], t1["pt"])[1]
                        + residual_stats(out["pt2"], t2["pt"])[1])
        m_enc = mass_of(out["pt1"], out["eta1"], out["phi1"],
                        out["pt2"], out["eta2"], out["phi2"])
        held = region != "jpsi"
        print(f"  {region:6s} n={n:6d} prior_muons={enc.n_prior:6d}  "
              f"rms {rb*100:5.3f}% -> {ra*100:5.3f}%  ratio {ra/rb:.3f}  "
              f"bias {bias_b*100:+.3f}% -> {bias_a*100:+.3f}%  "
              f"mass dev {np.median(m_enc)/m0-1:+.1e}  "
              f"[{'HELD OUT' if held else 'trained'}]")
        reports[region] = {
            "region": region, "held_out": held, "n_events": int(n),
            "prior_muons": int(enc.n_prior), "device": str(enc.device),
            "rms_before": rb, "rms_after": ra, "ratio": ra / rb,
            "bias_before": bias_b, "bias_after": bias_a,
            "median_mass": float(np.median(m_enc)),
            "mass_rel_dev": float(np.median(m_enc) / m0 - 1),
            "verdict": "PASS" if ra < rb else "FAIL"}
    (OUT / "encoder_kinfit.json").write_text(json.dumps(reports, indent=1),
                                             encoding="utf-8")
    npass = sum(1 for v in reports.values() if v["verdict"] == "PASS")
    print(f"  {npass}/{len(reports)} regions PASS  ->  "
          f"{OUT/'encoder_kinfit.json'}")
'''
s = s[:a] + new + s[b:]
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: all three regions")
