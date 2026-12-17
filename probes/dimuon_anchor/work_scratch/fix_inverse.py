import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/otus_core/physics.py")
s = p.read_text(encoding="utf-8")
old = "        ps = pv - coef[..., None] * beta - (gamma * p[\"e\"])[..., None] * beta"
new = ("        # inverse of the forward boost used in lorentz_boost_dimuon:\n"
       "        #   p_lab = p* + (g-1)(b.p*)/b2 * b + g*b*E*\n"
       "        # so p* = p_lab + (g-1)(b.p_lab)/b2 * b - g*b*E_lab\n"
       "        ps = pv + coef[..., None] * beta - (gamma * p[\"e\"])[..., None] * beta")
assert old in s, "target line not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("inverse boost sign fixed")
