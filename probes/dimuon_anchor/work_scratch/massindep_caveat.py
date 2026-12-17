import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = r"""and for the $Z$. Between 3.10 and 9.46~GeV the values agree to 13\%
($1.010\%$, $0.966\%$, $0.893\%$), i.e.\ the relative resolution is mass
independent over that range. The $Z$ is \emph{excluded}, and this is a result of"""
new = r"""and for the $Z$. Between 3.10 and 9.46~GeV the values agree to 13\%
($1.010\%$, $0.966\%$, $0.893\%$). They should be read with care: the three
resonances do not share the same kinematic distribution, so a common $\sigma_m/\mu$
at different mean $p_T$ is a statement about the combination
$\sigma_{\rm rel}(p_T)$ sampled at those $p_T$, not a proof of mass independence in
isolation. What supports the mass-independence reading is that the response is
conditioned on $(p_T,\eta)$ rather than on $m$ (\S\ref{sec:model}), so any residual
mass dependence would have to enter through kinematics alone. The $Z$ is
\emph{excluded}, and this is a result of"""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("mass-independence caveat added")
