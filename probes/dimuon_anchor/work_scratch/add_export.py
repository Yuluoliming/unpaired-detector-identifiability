import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/otus_core/__init__.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old_imp = "    dimuon_from_muons, dimuon_from_kinematics, lorentz_boost_dimuon, wrap_phi,\n"
new_imp = ("    dimuon_from_muons, dimuon_from_kinematics, lorentz_boost_dimuon, wrap_phi,\n"
           "    rebuild_at_mass_4vec, rescale_mass_4vec, rebuild_at_mass_4vec_from_kin,\n"
           "    rest_frame_directions, pair_observables_from_muons,\n")
assert old_imp in s
s = s.replace(old_imp, new_imp, 1)
old_all = '    "wrap_phi",\n'
new_all = ('    "wrap_phi",\n'
           '    "rebuild_at_mass_4vec", "rescale_mass_4vec", "rebuild_at_mass_4vec_from_kin",\n'
           '    "rest_frame_directions", "pair_observables_from_muons",\n')
assert old_all in s
s = s.replace(old_all, new_all, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("export list updated")
# the helper is currently called rebuild_at_mass_4vec; provide the _from_kin alias
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/otus_core/physics.py")
raw2 = q.read_bytes(); bom2 = raw2.startswith(b"\xef\xbb\xbf")
s2 = raw2.decode("utf-8-sig")
if "rebuild_at_mass_4vec_from_kin" not in s2:
    s2 = s2.rstrip() + ("\n\n# explicit alias: the (pt, eta, phi) entry point\n"
                        "rebuild_at_mass_4vec_from_kin = rebuild_at_mass_4vec\n")
    q.write_text(s2, encoding="utf-8-sig" if bom2 else "utf-8", newline="\n")
    ast.parse(s2)
    print("added the alias")
