import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/z_prior_resolution.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''    with np.load(HISTS) as z:
        edges = z["m_edges_z"].astype(np.float64)
        counts = z["h_z"].astype(np.float64)''',
'''    with np.load(HISTS) as z:
        edges = z["m_edges_z"].astype(np.float64)
        raw = np.asarray(z["h_z"])
    # h_z is NOT a 1-D histogram: it stores (mass bin, |eta| bin, pT bin), here
    # (1999, 4, 5). Treating it as 1-D is what produced the opaque
    # "`sigma` has incorrect shape" error, because x had 1999 entries and y had
    # 1999*4*5. The inclusive spectrum is the sum over the slice axes.
    counts = (raw.astype(np.float64).sum(axis=tuple(range(1, raw.ndim)))
              if raw.ndim > 1 else raw.astype(np.float64))
    assert counts.size == edges.size - 1, (counts.size, edges.size - 1)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: inclusive histogram")
