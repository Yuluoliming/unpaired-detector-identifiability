import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_rank.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''    rep = {
      "parameters": list(NAMES), "theta_truth": THETA0.tolist(),'''
new = '''    # save the per-cell Jacobian so the scaling with the number of cells can be
    # studied without recomputing it
    np.savez(ROOT / "results" / "ml" / "fisher_jacobian.npz",
             J=J, widths=w0, cells=np.array([[c[0], c[1]] for c in cells]))
    rep = {
      "parameters": list(NAMES), "theta_truth": THETA0.tolist(),'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("fisher_rank now saves the Jacobian")
