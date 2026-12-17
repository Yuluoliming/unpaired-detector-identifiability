import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/cycle_test.py")
s = p.read_text(encoding="utf-8")
old = """        x = {k: v[t] for k, v in kin.items()
             if k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
        enc = BayesEncoder(str(CKPT), region=region)"""
new = """        sel = {k: v[t] for k, v in kin.items()
               if k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
        # The cycle must be run on SIMULATED events. A first version cycled the
        # raw data window, which is background dominated (core sd 174 MeV against
        # an anchor sigma of 31 MeV), and compared its mass spread against the
        # encoder output whose mass is forced to m0 -- two different populations.
        # Truth is built at the PDG mass from the observed kinematics, then the
        # decoder produces the reconstruction that the cycle starts from.
        from otus_core import kin_from_muons, lorentz_boost_dimuon
        from ml.fastsim import pair_observables
        obs = pair_observables(sel["pt1"], sel["eta1"], sel["phi1"],
                               sel["pt2"], sel["eta2"], sel["phi2"])
        e1cm = 0.5 * (sel["eta1"] - sel["eta2"])
        f1cm = (sel["phi1"] - obs["phi"] + np.pi) % (2 * np.pi) - np.pi
        mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                        e1cm, f1cm)
        k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
        r0 = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],
                        k2["pt"], k2["eta"], k2["phi"], sel["q2"])
        x = {"pt1": r0["pt1"], "eta1": r0["eta1"], "phi1": r0["phi1"],
             "q1": sel["q1"], "pt2": r0["pt2"], "eta2": r0["eta2"],
             "phi2": r0["phi2"], "q2": sel["q2"]}
        truth = {"pt1": k1["pt"], "pt2": k2["pt"]}
        enc = BayesEncoder(str(CKPT), region=region)"""
assert old in s
s = s.replace(old, new)
s = s.replace('        ok = 0.8 <= sd_h / sd_x <= 1.45 and k < 0.25',
              '        ok = 0.8 <= sd_h / sd_x <= 1.45 and k < 0.25')
s = s.replace('''        rep[region] = {"ks_mm0": k, "sd_x_MeV": sd_x * 1000,''',
'''        rep[region] = {"ks_mm0": k, "sd_x_MeV": sd_x * 1000,
                       "truth_pt_rms": float(0.5 * (np.std(z["pt1"] / truth["pt1"] - 1)
                                                    + np.std(z["pt2"] / truth["pt2"] - 1))),''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: cycle on simulated events")
