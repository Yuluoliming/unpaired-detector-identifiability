import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/info_budget_curve.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
"""            sh = np.full(N_CELL, np.nan)
            th = np.full(N_CELL, np.nan)
            for c in range(N_CELL):
                sel = ch == c
                if sel.sum() >= 8:
                    sh[c] = core_sigma(ah[sel])
                    th[c] = tail_frac(ah[sel], sh[c])
            if np.isnan(sh).all():
                continue
            e = errs(sh, th)""",
"""            # Cells with too few pairs FALL BACK TO THE PRIOR. Dropping them
            # (leaving NaN and using nansum) averages the error only over the
            # well populated cells, which is a selection bias: that artefact
            # made n = 64 look better than n = 128.
            sh = np.full(N_CELL, ens_sig)
            th = np.full(N_CELL, ens_tf)
            for c in range(N_CELL):
                sel = ch == c
                if sel.sum() >= 8:
                    sh[c] = core_sigma(ah[sel])
                    th[c] = tail_frac(ah[sel], sh[c])
            e = errs(sh, th)""")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched:", "FALL BACK TO THE PRIOR" in s)
