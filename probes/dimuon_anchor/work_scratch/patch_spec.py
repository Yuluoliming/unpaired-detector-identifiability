import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/spectra_closure.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''def muon_arrays(p):
    return {"pt": np.concatenate([p["pt1"], p["pt2"]]),
            "abseta": np.concatenate([np.abs(p["eta1"]), np.abs(p["eta2"])])}''',
'''def muon_arrays(p):
    return {"pt": np.concatenate([p["pt1"], p["pt2"]]),
            "abseta": np.concatenate([np.abs(p["eta1"]), np.abs(p["eta2"])])}


def tile_w(w):
    """Per-muon weights: each pair weight applies to both muons (the bug that
    raised 'weights should have the same shape as a' was a 2N-vs-N mismatch)."""
    return np.concatenate([w, w])''')
s = s.replace(
'''        for name, dvals, svals, grid, xlab in (
                ("pt_pair", d["pt"], s_pair["pt"], bins["pt_pair"],
                 r"$p_T(\\mu\\mu)$ [GeV/$c$]"),
                ("pt_muon", muon_arrays(d)["pt"], s_mu["pt"], bins["pt_muon"],
                 r"$p_T(\\mu)$ [GeV/$c$]"),
                ("abseta_muon", muon_arrays(d)["abseta"], s_mu["abseta"],
                 bins["abseta_muon"], r"$|\\eta(\\mu)|$")):''',
'''        dm = muon_arrays(d)
        for name, dvals, svals, grid, xlab, dwgt in (
                ("pt_pair", d["pt"], s_pair["pt"], bins["pt_pair"],
                 r"$p_T(\\mu\\mu)$ [GeV/$c$]", w),
                ("pt_muon", dm["pt"], s_mu["pt"], bins["pt_muon"],
                 r"$p_T(\\mu)$ [GeV/$c$]", tile_w(w)),
                ("abseta_muon", dm["abseta"], s_mu["abseta"],
                 bins["abseta_muon"], r"$|\\eta(\\mu)|$", tile_w(w))):''')
s = s.replace('            hd, _ = np.histogram(dvals, bins=grid, weights=w)',
              '            hd, _ = np.histogram(dvals, bins=grid, weights=dwgt)')
# add the Z region and a signal/background estimate per region
s = s.replace('    for region in ("jpsi", "psi2s", "ups1s"):\n        m0 = RESONANCES[region].mass\n        sig = anc["regions"][region]["inclusive"]["fit"]["sigma"]',
'''    for region in ("jpsi", "psi2s", "ups1s", "z"):
        m0 = RESONANCES[region].mass
        fit = anc["regions"][region]["inclusive"]["fit"]
        sig = fit["sigma"]
        print(f"  {region}: anchor sigma {sig*1000:.1f} MeV, "
              f"signal yield {fit.get('yield_events', float('nan')):.3g}")''')
s = s.replace('    bins = {"pt_pair": np.linspace(0, 20, 41), "pt_muon": np.linspace(0, 15, 41),\n            "abseta_muon": np.linspace(0, 2.4, 25)}',
'''    bins = {"pt_pair": np.linspace(0, 20, 41), "pt_muon": np.linspace(0, 15, 41),
            "abseta_muon": np.linspace(0, 2.4, 25),
            "pt_pair_z": np.linspace(0, 60, 41), "pt_muon_z": np.linspace(0, 60, 41)}''')
s = s.replace('''                ("abseta_muon", dm["abseta"], s_mu["abseta"],
                 bins["abseta_muon"], r"$|\\eta(\\mu)|$", tile_w(w))):''',
'''                ("abseta_muon", dm["abseta"], s_mu["abseta"],
                 bins["abseta_muon"], r"$|\\eta(\\mu)|$", tile_w(w)),
                ("pt_pair_z", d["pt"], s_pair["pt"], bins["pt_pair_z"],
                 r"$p_T(\\mu\\mu)$ [GeV/$c$]", w),
                ("pt_muon_z", dm["pt"], s_mu["pt"], bins["pt_muon_z"],
                 r"$p_T(\\mu)$ [GeV/$c$]", tile_w(w))):''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched")
