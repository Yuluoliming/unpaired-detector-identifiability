import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/spectra_closure.py")
s = p.read_text(encoding="utf-8")

s = s.replace('''    bins = {"pt_pair": np.linspace(0, 20, 41), "pt_muon": np.linspace(0, 15, 41),
            "abseta_muon": np.linspace(0, 2.4, 25),
            "pt_pair_z": np.linspace(0, 60, 41), "pt_muon_z": np.linspace(0, 60, 41)}''',
'''    # The ranges must cover the data. These were 0-20 (pair) and 0-15 (muon),
    # which truncated the distributions: the reported "median data 14.2" for the
    # pair pT was an artefact of the upper edge, not a measured median (the true
    # value is ~26 GeV). The `_z` duplicates computed the same quantity with the
    # correct 0-60 range and were the only trustworthy entries; the primaries now
    # use that range and the duplicates are gone.
    bins = {"pt_pair": np.linspace(0, 60, 41), "pt_muon": np.linspace(0, 60, 41),
            "abseta_muon": np.linspace(0, 2.4, 25)}''')

s = s.replace('''                ("abseta_muon", dm["abseta"], s_mu["abseta"],
                 bins["abseta_muon"], r"$|\\eta(\\mu)|$", tile_w(w)),
                ("pt_pair_z", d["pt"], s_pair["pt"], bins["pt_pair_z"],
                 r"$p_T(\\mu\\mu)$ [GeV/$c$]", w),
                ("pt_muon_z", dm["pt"], s_mu["pt"], bins["pt_muon_z"],
                 r"$p_T(\\mu)$ [GeV/$c$]", tile_w(w))):''',
'''                ("abseta_muon", dm["abseta"], s_mu["abseta"],
                 bins["abseta_muon"], r"$|\\eta(\\mu)|$", tile_w(w))):''')
p.write_text(s, encoding="utf-8", newline="\n")
print("bins fixed; duplicates removed")
