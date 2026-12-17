import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/angle_residual.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
s = s.replace('''            u = rng.normal(size=n); u /= np.linalg.norm(u, axis=0, keepdims=True) \\
                if False else 1.0
            # isotropic direction
''', '''            # isotropic direction
''')
s = s.replace("            m1, m2 = lorentz_boost_dimuon(pt, y, 0.0, M0, eta_cm, ph)",
              "            m1, m2 = lorentz_boost_dimuon(np.full(n, pt), np.full(n, y),\n"
              "                                          np.zeros(n), M0, eta_cm, ph)")
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("broadcasting fixed, stray line removed")
