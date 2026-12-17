import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/zprior.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''def observed_pairs(region: str, cap: int = 400_000) -> np.ndarray:
    """Pair-level (pt, y) of the real data inside the resonance window."""
    lo, hi = OBS_WINDOW[region]''',
'''def observed_pairs(region: str, cap: int = 400_000,
                   nmuon_max: int | None = None) -> dict:
    """Pair-level (pt, y) of the real data inside the resonance window.

    nmuon_max=2 keeps only two-muon events. The resonance windows are otherwise
    dominated by random pairs from high-multiplicity events: in the J/psi window
    the raw median pair pT is 26 GeV (combinatorial) versus 2.4 GeV in the Pythia
    prior, which makes any prior-vs-data KS meaningless. Restricting to nMuon == 2
    is the cheapest way to see the actual signal kinematics.
    """
    lo, hi = OBS_WINDOW[region]''')
s = s.replace(
'''            sel = (m >= lo) & (m <= hi)
            if not sel.any():
                continue
            pts.append(z["pt"][sel].astype(np.float64))
            ys.append(z["y"][sel].astype(np.float64))
            tot += int(sel.sum())''',
'''            sel = (m >= lo) & (m <= hi)
            if nmuon_max is not None:
                sel = sel & (z["nMuon"] == nmuon_max)
            if not sel.any():
                continue
            pts.append(z["pt"][sel].astype(np.float64))
            ys.append(z["y"][sel].astype(np.float64))
            tot += int(sel.sum())''')
s = s.replace(
'''    print(f"{'region':7s} {'z pairs':>8s} {'data pairs':>11s} "
          f"{'KS(pT_pair)':>12s} {'KS(y_pair)':>11s} "
          f"{'z med pT':>9s} {'data med pT':>12s}")''',
'''    print(f"{'region':7s} {'z pairs':>8s} {'data(all)':>10s} {'data(nMu=2)':>12s} "
          f"{'KS_pT all':>10s} {'KS_pT nMu2':>11s} {'z med pT':>9s} "
          f"{'d med pT':>9s} {'d2 med pT':>10s}")''')
s = s.replace(
'''        dp = observed_pairs(region)
        k_pt = ks(zp["pt"], dp["pt"])
        k_y = ks(zp["y"], dp["y"])
        rows.append({"region": region, "n_z": int(zp["pt"].size),
                     "n_data": int(dp["pt"].size),
                     "ks_pt_pair": k_pt, "ks_y_pair": k_y,
                     "z_median_pt": float(np.median(zp["pt"])),
                     "data_median_pt": float(np.median(dp["pt"])),
                     "kg_per_minbias_event": None})
        print(f"{region:7s} {zp['pt'].size:8d} {dp['pt'].size:11d} "
              f"{k_pt:12.4f} {k_y:11.4f} {np.median(zp['pt']):9.3f} "
              f"{np.median(dp['pt']):12.3f}")''',
'''        dp = observed_pairs(region)
        d2 = observed_pairs(region, nmuon_max=2)
        k_pt = ks(zp["pt"], dp["pt"])
        k2 = ks(zp["pt"], d2["pt"])
        rows.append({"region": region, "n_z": int(zp["pt"].size),
                     "n_data_all": int(dp["pt"].size),
                     "n_data_nmu2": int(d2["pt"].size),
                     "ks_pt_all": k_pt, "ks_pt_nmu2": k2,
                     "ks_y_nmu2": ks(zp["y"], d2["y"]),
                     "z_median_pt": float(np.median(zp["pt"])),
                     "data_median_pt_all": float(np.median(dp["pt"])),
                     "data_median_pt_nmu2": float(np.median(d2["pt"]))})
        print(f"{region:7s} {zp['pt'].size:8d} {dp['pt'].size:10d} "
              f"{d2['pt'].size:12d} {k_pt:10.4f} {k2:11.4f} "
              f"{np.median(zp['pt']):9.3f} {np.median(dp['pt']):9.3f} "
              f"{np.median(d2['pt']):10.3f}")''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: nMuon==2 comparison")
