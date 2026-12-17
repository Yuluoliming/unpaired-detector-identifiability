import pathlib, ast
ROOT = pathlib.Path(".")

def load(p):
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    return raw.decode("utf-8-sig"), bom

def save(p, s, bom):
    p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")

EDITS = {
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py": [
('''        eta1_cm = 0.5 * (kin["eta1"][take] - kin["eta2"][take])
        phi1_cm = wrap(kin["phi1"][take] - obs["phi"])
        mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                        eta1_cm, phi1_cm)''',
'''        mu1, mu2 = rebuild_at_mass_4vec(
            kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
            kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)'''),
],
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_encoder.py": [
('''    eta1_cm = 0.5 * (kin["eta1"][take] - kin["eta2"][take])
    phi1_cm = wrap(kin["phi1"][take] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                    eta1_cm, phi1_cm)''',
'''    mu1, mu2 = rebuild_at_mass_4vec(
        kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
        kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)'''),
],
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_forward.py": [
('''    eta1_cm = 0.5 * (d["eta1"] - d["eta2"])
    phi1_cm = wrap(d["phi1"] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                    eta1_cm, phi1_cm)''',
'''    mu1, mu2 = rebuild_at_mass_4vec(
        d["pt1"], d["eta1"], d["phi1"], d["pt2"], d["eta2"], d["phi2"], m0)'''),
],
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py": [
('''    eta1_cm = 0.5 * (kin["eta1"][take] - kin["eta2"][take])
    phi1_cm = wrap(kin["phi1"][take] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                    eta1_cm, phi1_cm)''',
'''    mu1, mu2 = rebuild_at_mass_4vec(
        kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
        kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)'''),
],
}
for f, pairs in EDITS.items():
    p = ROOT / f
    if not p.exists():
        print(f"  SKIP  {f} (missing)"); continue
    s, bom = load(p)
    n = 0
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new, 1); n += 1
        else:
            print(f"  note  {f}: pattern already replaced or absent")
    if "rebuild_at_mass_4vec" in s and "rebuild_at_mass_4vec," not in s:
        # add to the import list
        if "lorentz_boost_dimuon," in s:
            s = s.replace("lorentz_boost_dimuon,", "lorentz_boost_dimuon,\n    rebuild_at_mass_4vec,", 1)
        else:
            s = s.replace("lorentz_boost_dimuon", "lorentz_boost_dimuon, rebuild_at_mass_4vec", 1)
    save(p, s, bom)
    ast.parse(s)
    print(f"  OK    {f}  ({n} replacement, bom={bom})")
