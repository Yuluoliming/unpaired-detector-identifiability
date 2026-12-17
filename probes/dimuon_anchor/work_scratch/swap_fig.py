import pathlib, re
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")

# 1) text: point at the new figure
s = s.replace(r"""closure; Fig.~\ref{fig:ups} shows the held-out $\Upsilon(1S)$ peak and
Fig.~\ref{fig:upsres} the per-slice resolution comparison.""",
r"""closure; Fig.~\ref{fig:massresp} shows the mass response of the trained region
next to the two held-out ones, and Fig.~\ref{fig:upsres} the per-slice
resolution comparison. The $Z$ is absent from the mass-response panel on
purpose: its quadratic background absorbs $2.66\times10^{6}$ of the
$3.02\times10^{6}$ events in the window, so for the $Z$ a
``simulator + fitted background'' curve measures the fit, not the simulator. The
same degeneracy is why the $Z$ is excluded from the anchor table.""")

# 2) replace the old two-panel figure block with the three-region figure
start = s.index(r"\begin{figure}[t]" , s.index(r"refstyle_simulator_data_ups1s_mass.png") - 400)
end = s.index(r"\end{figure}", s.index(r"refstyle_simulator_data_psi2s_mass.png")) + len(r"\end{figure}")
new = r"""\begin{figure}[t]
\centering
\includegraphics[width=0.95\textwidth]{mass_response_three_regions.png}
\caption{Mass response of the fast simulator, in the same layout for the trained
region and the two held-out regions. Black is the raw CMS data and the blue
dashed curve is the simulated signal scaled to the fitted yield plus the fitted
Gaussian+quadratic background, i.e.\ both curves contain the same background.
The truth kinematics are the observed pairs boosted to the PDG mass, which folds
in the trigger acceptance; feeding the generator prior instead widens the peak
visibly, because the resolution depends on $p_T$. Median simulator/data ratios
are 1.043, 1.011 and 1.005, with Kolmogorov--Smirnov distances 0.015, 0.008 and
0.007. The $1.3$--$1.4$ shelf near 3.26~GeV in the $J/\psi$ panel is the
$\psi(2S)$ shoulder leaking into the window, present in the data as well.}
\label{fig:massresp}
\end{figure}"""
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8", newline="\n")
print("figure replaced; leftover refs:",
      s.count("refstyle_simulator_data_ups1s_mass"), s.count("refstyle_simulator_data_psi2s_mass"))
