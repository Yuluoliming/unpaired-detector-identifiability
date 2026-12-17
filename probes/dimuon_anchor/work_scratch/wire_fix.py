import pathlib, ast
ROOT = pathlib.Path(".")

EDITS = {
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py": [
('''        eta1_cm = 0.5 * (kin["eta1"][take] - kin["eta2"][take])
        phi1_cm = wrap(kin["phi1"][take] - obs["phi"])
        m0 = RESONANCES[region].mass
        mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                        eta1_cm, phi1_cm)''',
'''        m0 = RESONANCES[region].mass
        # CORRECTED: rebuild at the exact mass keeping the rest-frame decay angles
        # of the OBSERVED event. The old 0.5*(eta1-eta2) form is only valid for a
        # pair without a transverse boost; the median J/psi pair pT here is 26 GeV,
        # so it was wrong for essentially every event.
        mu1, mu2 = rebuild_at_mass_4vec(
            kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
            kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)'''),
],
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py": [
('''    eta1_cm = 0.5 * (kin["eta1"][src] - kin["eta2"][src])
    phi1_cm = wrap(kin["phi1"][src] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                    eta1_cm, phi1_cm)''',
'''    # CORRECTED inverse: rest-frame angles from the observed event, not the lab
    # pseudorapidity difference.
    mu1, mu2 = rebuild_at_mass_4vec(
        kin["pt1"][src], kin["eta1"][src], kin["phi1"][src],
        kin["pt2"][src], kin["eta2"][src], kin["phi2"][src], m0)'''),
],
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
IMPORT_OLD = "lorentz_boost_dimuon"
for f, pairs in EDITS.items():
    p = ROOT / f
    s = p.read_text(encoding="utf-8")
    n = 0
    for old, new in pairs:
        if old not in s:
            print(f"  MISS  {f}")
            continue
        s = s.replace(old, new, 1); n += 1
    # make sure rebuild_at_mass_4vec is imported
    if "rebuild_at_mass_4vec" in s and "rebuild_at_mass_4vec," not in s.split("\n\n")[0]:
        if "lorentz_boost_dimuon," in s:
            s = s.replace("lorentz_boost_dimuon,", "lorentz_boost_dimuon,\n    rebuild_at_mass_4vec,", 1)
        elif "lorentz_boost_dimuon" in s:
            s = s.replace("lorentz_boost_dimuon", "lorentz_boost_dimuon, rebuild_at_mass_4vec", 1)
    p.write_text(s, encoding="utf-8", newline="\n")
    ast.parse(s)
    print(f"  OK    {f}  ({n} replacement)")
