import pathlib, ast
# point the two data-driven figures at the CORRECTED artifacts
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = 'HIST = ROOT / "results" / "ml" / "hist_validation.json"'
new = ('HIST = ROOT / "results" / "ml" / "v10_fixedboost" / "hist_validation.json"\n'
       '# corrected reconstruction (S6); the top-level hist_validation.json predates the fix')
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("  fig_extrapolation -> corrected validation")

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = 'CKPT = ROOT / "results" / "ml" / "neural_response_v7.pt"'
new = ('CKPT = ROOT / "results" / "ml" / "neural_response_v10_fixedboost.pt"\n'
       '# corrected reconstruction (S6); v7 predates the inverse-boost fix')
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("  fig_mass_response -> corrected checkpoint")
