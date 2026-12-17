import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/samesign_background.py")
s = p.read_text(encoding="utf-8")
bad = '    sig_m = np.load(ZPRIOR)["z__m"] + rng.normal(0.0, SMEAR_GEV, size=0)  # placeholder\n'
assert bad in s
s = s.replace(bad, "", 1)
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("placeholder removed")
for i,l in enumerate(s.splitlines(),1):
    if "smear" in l.lower() or "SMEAR" in l: print(f"  {i}: {l.strip()}")
