import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
start = next(k for k,l in enumerate(lines) if l.strip().startswith("chk = lorentz_boost_dimuon("))
end = next(k for k,l in enumerate(lines) if "self.truth_mass_dev = float" in l)
# the deviation expression may span to the closing paren a few lines below
close = end
while "))" not in lines[close]:
    close += 1
new = [
"        # regression guard: the rebuilt pairs must sit exactly at m0. If this",
"        # ever grows, the inverse boost has broken again.",
"        mo = pair_observables(np.asarray(k1[\"pt\"]), np.asarray(k1[\"eta\"]), np.asarray(k1[\"phi\"]),",
"                              np.asarray(k2[\"pt\"]), np.asarray(k2[\"eta\"]), np.asarray(k2[\"phi\"]))",
"        self.truth_mass_dev = float(np.max(np.abs(np.asarray(mo[\"m\"]) - m0)))",
]
lines[start:close+1] = new
s = "\n".join(lines)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("chk block replaced with the mass-invariant guard")
for k in range(start-2, start+6): print(f"  {k+1}: {lines[k]}")
