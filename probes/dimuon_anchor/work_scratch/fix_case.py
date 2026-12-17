import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/boost_roundtrip.py")
s = p.read_text(encoding="utf-8")
old_start = s.index("    pt_pair, y, phi_pair = 25.0, 0.0, 0.0")
old_end = s.index("    print(\"T0  build a J/psi at pair pT = 25 GeV with two equal-pT muons\")")
new = '''    pt_pair, y, phi_pair = 25.0, 0.0, 0.0
    # The balanced configuration: the decay axis perpendicular to the boost
    # direction gives both muons the same lab pT. That is eta* = 0, phi* = pi/2,
    # which is also the default phi1_cm in the production code.
    eta_cm0, phi_cm0 = 0.0, np.pi / 2.0
    mu1, mu2 = lab_muons(pt_pair, y, phi_pair, M0, eta_cm0, phi_cm0)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    obs0 = pair_observables(k1["pt"], k1["eta"], k1["phi"],
                            k2["pt"], k2["eta"], k2["phi"])
'''
s = s[:old_start] + new + s[old_end:]
s = s.replace('                "eta_star_used": float(eta_cm0),',
              '                "eta_star_used": float(eta_cm0), "phi_star_used": float(phi_cm0),')
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("test case rebuilt as eta*=0, phi*=pi/2")
