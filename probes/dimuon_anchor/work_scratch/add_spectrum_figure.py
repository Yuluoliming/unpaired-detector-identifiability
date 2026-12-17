"""Put the mass-spectrum panel into the paper.

The paper has argued about widths in tables; it had no figure showing the thing
itself. This inserts the background-subtracted mass comparison and one sentence of
caption, placed in the closure subsection.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

anchor = r"\subsection{Spectral closure and its limit}"
assert anchor in s, "closure subsection not found"

fig = r"""\begin{figure}[t]
\centering
\includegraphics[width=0.62\textwidth]{spectra/spectrum_xspace_m.png}
\caption{The delivered simulator against the data in the $J/\psi$ window, with the
sidebands subtracted and the simulation normalised to the measured signal yield. The
core is reproduced to the accuracy the closure table reports; the right-hand shoulder
is where the simulator's tail is too heavy, which is the same deficit measured
quantitatively in \S\ref{sec:tail}. The full figure set --- pair $p_T$, $p_x$, $p_y$,
$p_z$ and the components in both map directions --- is in
\texttt{results/figures/spectra/}.}
\label{fig:spectrum}
\end{figure}

"""

s = s.replace(anchor, fig + anchor, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("mass-spectrum figure inserted before the spectral-closure subsection")
