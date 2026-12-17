import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/mc/build_zprior_npz.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''TOL = 0.005''',
'''TOL = 0.005
# Per-source mass windows. MG5's `p p > z > mu+ mu-` only had a LOWER cut
# (mmll >= 50), so the Z propagator tail produced a few events up to ~670 GeV;
# with them in the sample the truth mass deviation reached 577 GeV and training
# on the prior collapsed the closure to 1/36. Every sample is now windowed.
MASS_WINDOW = {"z": (60.0, 120.0), "jpsi": (2.80, 3.40),
               "psi2s": (3.40, 4.00), "ups1s": (9.00, 9.90),
               "ups2s": (9.60, 10.40)}''')
s = s.replace('''def read_csv(path: Path, allowed: set[str]):
    rows: dict[str, list[list[float]]] = {s: [] for s in allowed}
    bad = 0''',
'''def read_csv(path: Path, allowed: set[str]):
    rows: dict[str, list[list[float]]] = {s: [] for s in allowed}
    bad = 0
    out_of_window = 0''')
s = s.replace('''            try:
                rows[src].append([float(r[c]) for c in COLS])
            except (TypeError, ValueError):
                bad += 1
    return {k: np.asarray(v, dtype=np.float64) for k, v in rows.items() if v}, bad''',
'''            try:
                vals = [float(r[c]) for c in COLS]
            except (TypeError, ValueError):
                bad += 1
                continue
            lo, hi = MASS_WINDOW.get(src, (-np.inf, np.inf))
            if not (lo <= vals[0] <= hi):
                out_of_window += 1
                continue
            rows[src].append(vals)
    return ({k: np.asarray(v, dtype=np.float64) for k, v in rows.items() if v},
            bad, out_of_window)''')
s = s.replace('''        data, bad = read_csv(p, allowed)
        report["rejected_rows"] += bad''',
'''        data, bad, oow = read_csv(p, allowed)
        report["rejected_rows"] += bad
        report.setdefault("cut_by_mass_window", {})[name] = oow''')
s = s.replace('''            report["sources"][src] = {"file": name, "n": int(arr.shape[0]),
                                      "rejected_in_file": bad}''',
'''            report["sources"][src] = {"file": name, "n": int(arr.shape[0]),
                                      "rejected_in_file": bad,
                                      "cut_by_mass_window": oow}''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched mass windows")
