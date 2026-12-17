import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/extA_feasibility.py")
s = p.read_text(encoding="utf-8")
s = s.replace("from ml.fastsim import FastSimulator  # noqa: E402",
              "from ml.fastsim import FastSimulator, _fourvec  # noqa: E402")
s = s.replace('''        r1 = sim.reco_from_truth(tp["pt1"], tp["eta1"], tp["phi1"], tp["q1"])
        r2 = sim.reco_from_truth(tp["pt2"], tp["eta2"], tp["phi2"], tp["q2"])
        mt = sim.dimuon_mass_from_reco(r1, r2) if hasattr(sim, "dimuon_mass_from_reco") else None
        if mt is None:
            px1, py1, pz1, e1 = sim._fourvec(r1["pt"], r1["eta"], r1["phi"])
            px2, py2, pz2, e2 = sim._fourvec(r2["pt"], r2["eta"], r2["phi"])
            e1 = torch.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + 0.10566 ** 2)
            e2 = torch.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + 0.10566 ** 2)
            m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
            mt = torch.sqrt(m2.clamp_min(1e-8))''',
'''        r1 = sim.reco_from_truth(tp["pt1"], tp["eta1"], tp["phi1"], tp["q1"])
        r2 = sim.reco_from_truth(tp["pt2"], tp["eta2"], tp["phi2"], tp["q2"])
        px1, py1, pz1, e1 = _fourvec(r1["pt"], r1["eta"], r1["phi"])
        px2, py2, pz2, e2 = _fourvec(r2["pt"], r2["eta"], r2["phi"])
        m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
        mt = torch.sqrt(m2.clamp_min(1e-8))''')
p.write_text(s, encoding="utf-8", newline="\n")
print("fixed the four-vector helper")
