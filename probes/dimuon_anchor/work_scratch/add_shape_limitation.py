"""Add the peak-shape limitation and the v22 ablation to the paper.

Two facts that belong together:
  * the delivered simulator's global J/psi peak is 28% wider (FWHM) than the data's,
    with the peak position agreeing to 0.7 MeV once the angular cap is tightened;
  * tightening that cap improves the visible shape by 17 points and costs seven closure
    slices.

Neither metric can arbitrate, which is the paper's own thesis. The honest move is to
state both and keep the calibrated model.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

ANCHOR = r"\paragraph{What the closure cannot certify, measured directly.}"
assert ANCHOR in s, "anchor not found"

block = r"""\paragraph{The global peak shape is broader than the data's.} Comparing the two
distributions inside $\pm60$~MeV of the peak --- where the combinatoric background is a
few percent, so the comparison is about the response rather than about a background
model --- the delivered simulator's peak is $3.2$~MeV low and its FWHM is $28\%$ wider
than the data's, with a correspondingly lower maximum (\texttt{core\_shape\_compare.json}).

The cause is a training choice, and it is instructive. The model caps each component's
scale per dimension at \texttt{sig\_hi} $=(0.06, 0.35, 0.35)$ for $(\Delta p_T/p_T,
\Delta\eta, \Delta\phi)$. The measured angular resolution is $\sim10^{-4}$, so the cap
leaves three orders of magnitude of headroom, and a small fraction of muons receive
angular smearing far beyond what the detector does. Those events are too few to move a
fitted width but they broaden the distribution bin by bin.

Tightening the cap to $0.01$ confirms the diagnosis and exposes the cost:

\begin{center}
\begin{tabular}{lcc}
\toprule
model & closure (10\% band) & FWHM, FWHM offset \\
\midrule
delivered ($\texttt{sig\_hi} = 0.35$) & $28/36$ & $+27.8\%$ \\
tight cap ($\texttt{sig\_hi} = 0.01$) & $21/36$ & $+11.1\%$ \\
\bottomrule
\end{tabular}
\end{center}

The tight cap improves the global shape by seventeen percentage points and the peak
position by $2.6$~MeV, and costs seven closure slices. Neither metric arbitrates between
the two, which is this paper's own thesis about the closure; the delivered checkpoint is
therefore the calibrated one, and the shape limitation is stated rather than traded away
silently (\texttt{v22\_tradeoff.json}).

"""

s = s.replace(ANCHOR, block + ANCHOR, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("peak-shape limitation and v22 ablation added")
