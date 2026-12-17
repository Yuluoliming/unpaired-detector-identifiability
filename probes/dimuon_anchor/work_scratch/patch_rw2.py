import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''        grid = np.linspace(0.0, 30.0, 31)
        hp, _ = np.histogram(arr["pt"], bins=grid)
        hd, _ = np.histogram(kin["pt"], bins=grid)''',
'''        grid = np.linspace(0.0, 30.0, 31)
        hp, _ = np.histogram(arr["pt"], bins=grid)
        # load_kinematics has no "pt" key: the pair pT must be built from the
        # two muons (KeyError: 'pt' the first time round).
        d_obs = pair_observables(kin["pt1"], kin["eta1"], kin["phi1"],
                                 kin["pt2"], kin["eta2"], kin["phi2"])
        hd, _ = np.histogram(d_obs["pt"], bins=grid)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched pair pT")
