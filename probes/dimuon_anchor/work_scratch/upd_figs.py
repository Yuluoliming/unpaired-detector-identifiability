import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
old = r"""\begin{figure}[t]
\centering
\includegraphics[width=0.46\textwidth]{ratio_data_simulator_ups1s_mass.png}
\caption{Held-out $\Upsilon(1S)$ peak: data (black) versus the simulator after
matching the fitted combinatorial background (blue dashed). The ratio panel is
restricted to the peak core because outside it the model has no learned tails.}
\label{fig:ups}
\end{figure}"""
new = r"""\begin{figure}[t]
\centering
\includegraphics[width=0.45\textwidth]{refstyle_simulator_data_ups1s_mass.png}
\hfill
\includegraphics[width=0.45\textwidth]{refstyle_simulator_data_psi2s_mass.png}
\caption{Signal plus fitted combinatorial background from the simulator (blue
dashed) against the data (black) for the two held-out regions, $\Upsilon(1S)$
(left) and $\psi(2S)$ (right). Ratios are $\tilde{x}/x$ with the reference
error prescription $\sqrt{1/n_2+1/n_1}$; medians are 0.996 and 1.011 with
$\chi^2/\mathrm{ndf}$ 3.0 and 2.2 over 50 bins.}
\label{fig:ups}
\end{figure}"""
assert old in s
s = s.replace(old, new)
p.write_text(s, encoding="utf-8", newline="\n")
print("paper figures updated")
