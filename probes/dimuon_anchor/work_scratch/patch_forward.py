import re, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_forward.py")
s = p.read_text(encoding="utf-8")
# load the anchor binning, and use the anchor fit window instead of slice windows
s = s.replace(
"""    anchor_map = load_shape_targets()
    print(f"anchor slices available for window sizing: {len(anchor_map)}")""",
"""    _hz = np.load(ROOT / "work" / "hists" / "anchor_mass_hists.npz")
    print("binning and fit windows copied verbatim from code/measure_anchor.py")""")
s = s.replace(
"""                # per-slice windows sized from the slice's own measured width
                anchor = anchor_map.get((region, ie, ip))
                fit_w, wide_w = slice_windows(
                    anchor["sigma"] if anchor else None, m0)
                sedges = np.linspace(wide_w[0], wide_w[1], 241)
                scenter = 0.5 * (sedges[:-1] + sedges[1:])""",
"""                fit_w = ANCHOR_FIT_WINDOW[region]
                sedges = _hz[f"m_edges_{region}"]
                scenter = 0.5 * (sedges[:-1] + sedges[1:])""")
p.write_text(s, encoding="utf-8")
print("patched")
