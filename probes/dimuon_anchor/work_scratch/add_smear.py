import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/samesign_background.py")
s = p.read_text(encoding="utf-8")
s = s.replace('ZPRIOR = ROOT / "work" / "zpriors" / "dimuon_zprior.npz"',
              'ZPRIOR = ROOT / "work" / "zpriors" / "dimuon_zprior.npz"\n'
              'SMEAR_GEV = 0.807   # the measured Z resolution; the templates are truth level')
s = s.replace('''    sig_m = np.load(ZPRIOR)["z__m"]
    cont_m = np.loadtxt(CONT, delimiter=",", skiprows=1, usecols=1)''',
'''    rng = np.random.default_rng(7)
    sig_m = np.load(ZPRIOR)["z__m"] + rng.normal(0.0, SMEAR_GEV, size=0)  # placeholder
    sig_raw = np.load(ZPRIOR)["z__m"]
    cont_raw = np.loadtxt(CONT, delimiter=",", skiprows=1, usecols=1)
    # the templates are TRUTH LEVEL (no detector resolution); the data are not.
    # Smear them by the measured Z resolution before any shape comparison.
    sig_m = sig_raw + rng.normal(0.0, SMEAR_GEV, size=sig_raw.size)
    cont_m = cont_raw + rng.normal(0.0, SMEAR_GEV, size=cont_raw.size)
    print(f"  templates smeared by {SMEAR_GEV:.3f} GeV (the measured resolution)")''')
s = s.replace('    print(f"  OS: {m_os.size:,} pairs   SS: {m_ss.size:,} pairs   "',
              '    print(f"  continuum template: {len(np.loadtxt(CONT, delimiter=chr(44), skiprows=1, usecols=1)):,} pairs")\n'
              '    print(f"  OS: {m_os.size:,} pairs   SS: {m_ss.size:,} pairs   "')
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("smearing applied to both templates")
