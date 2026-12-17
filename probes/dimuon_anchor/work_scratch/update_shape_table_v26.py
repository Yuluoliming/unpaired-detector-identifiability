"""The paper's peak-shape table still describes v17 as delivered.

The delivered checkpoint is now v26, whose FWHM excess is +14% rather than +28% and whose
angular bias is ~2 mrad rather than 22-30. The trade-off table keeps all three arms
because the trade-off is the finding, but the "delivered" label must follow the model.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = r"""\begin{tabular}{lcc}
\toprule
model & closure (10\% band) & FWHM, FWHM offset \\
\midrule
delivered ($\texttt{sig\_hi} = 0.35$) & $28/36$ & $+27.8\%$ \\
tight cap ($\texttt{sig\_hi} = 0.01$) & $21/36$ & $+11.1\%$ \\
\bottomrule
\end{tabular}"""
new = r"""\begin{tabular}{lcc}
\toprule
model & closure (10\% band) & FWHM offset \\
\midrule
loose angular cap ($\texttt{sig\_hi} = 0.35$) & $28/36$ & $+27.8\%$ \\
tight cap ($0.01$), no mean bound & $21/36$ & $+11.1\%$ \\
tight cap + mean-residual bound & $21/36$ & $+13.9\%$ \\
\bottomrule
\end{tabular}"""
assert old in s, "trade-off table not found"
s = s.replace(old, new, 1)

old2 = r"""The tight cap improves the global shape by seventeen percentage points and the peak
position by $2.6$~MeV, and costs seven closure slices. Neither metric arbitrates between
the two, which is this paper's own thesis about the closure; the delivered checkpoint is
therefore the calibrated one, and the shape limitation is stated rather than traded away
silently (\texttt{v22\_tradeoff.json})."""
new2 = r"""The tight cap improves the global shape by seventeen percentage points and the peak
position by $2.6$~MeV, and costs seven closure slices. Neither metric arbitrates, which is
this paper's own thesis about the closure --- so the choice was made on a third: the
Wasserstein gauge, which removes the reference fluctuation. There the loose-cap model
scores $2.04$, meaning its mass distribution is twice as far from the data as applying no
correction at all, against $0.30$ for the tight cap
(\texttt{checkpoint\_gauge\_compare.json}). The delivered checkpoint is therefore the
tight-cap model with the mean-residual bound (\texttt{v26}), which also reduces the
unconstrained angular offset from $22$--$30$~mrad to about $2$~mrad."""
assert old2 in s, "trade-off prose not found"
s = s.replace(old2, new2, 1)

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("peak-shape table and prose updated for the v26 delivery")
