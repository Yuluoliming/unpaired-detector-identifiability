import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/info_budget_synth.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
"""            est = np.zeros((ncell, A_EDGES.size - 1))
            for c in range(ncell):
                sel = ch == c
                if sel.sum() >= 5:
                    est[c] = np.histogram(ah[sel], bins=A_EDGES)[0]
            # cells with too few pairs fall back to the ensemble shape
            for c in range(ncell):
                if est[c].sum() < 5:
                    est[c] = base_hist[c]""",
"""            # SHRINKAGE instead of a hard fallback threshold: blend the cell
            # histogram with the ensemble prior using K_PSEUDO pseudo-counts.
            # A hard "need >= 5 events or use the prior" rule made the curve
            # artefactually flat for n <= 16 and produced a spurious hump at
            # n = 32-128 where a sparse histogram is worse than the prior -- a
            # real bias-variance effect, but the flat part was the artefact.
            est = np.zeros((ncell, A_EDGES.size - 1))
            for c in range(ncell):
                sel = ch == c
                m = int(sel.sum())
                cell_hist = (np.histogram(ah[sel], bins=A_EDGES)[0].astype(float)
                             if m else np.zeros(A_EDGES.size - 1))
                wgt = m / (m + K_PSEUDO)
                est[c] = wgt * cell_hist + (1.0 - wgt) * base_hist[c]""")
s = s.replace("M0 = 3.0969", "M0 = 3.0969\nK_PSEUDO = 50.0   # shrinkage pseudo-counts toward the ensemble prior")
s = s.replace('"estimator": "binned histogram (no neural network, no optimiser)",',
              '"estimator": "binned histogram with shrinkage toward the ensemble prior (K_PSEUDO=%g); no neural network, no optimiser" % K_PSEUDO,')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched:", "K_PSEUDO = 50.0" in s)
