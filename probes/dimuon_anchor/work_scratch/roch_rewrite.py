import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith(r"A five-parameter family of the Rochester form,"))
i1 = next(k for k,l in enumerate(lines) if k > i0 and "capacity is not what is missing." in l)
new = r"""A five-parameter family of the Rochester form,
$\sigma_{\rm rel}(p_T,\eta)=\sqrt{a(\eta)^2+(b\,p_T)^2}$ with
$a(\eta)=a_0(1+s\,\eta^2)$ plus two angular widths, was fitted on the same 12
usable $J/\psi$ anchors with the same loss, the same truth construction (including
the corrected inverse boost) and the same tail budget, and evaluated on the same
held-out bins (\texttt{baseline\_matched.json}). Comparing on the 34 bins both
methods occupy, the family passes $80\%$ of the out-of-sample slices against the
network's $50\%$, and its mean squared log ratio is $0.0085$ against $0.0214$. A
paired bootstrap over bins puts the difference at $30\pm15$ percentage points in
pass fraction and $+0.013\pm0.010$ in the continuous score, i.e.\ the family is
better in $93\%$ of resamples. On the 14 common $J/\psi$ bins it passes $14/14$
against the network's $11/14$.

The analytical baseline is therefore not merely competitive; it is better, with
five parameters against $20{,}559$. That is the opposite of what one might hope
for from a neural model, and it is the informative outcome. It says that the
binding constraint here is the information in the anchors, not the capacity of the
model: a flexible network, given the same anchors, can fit them and still
generalise worse than a rigid family whose functional form happens to match the
physics. The neural response is used in this paper because it can express
structure the family cannot (a non-Gaussian core, a tail), not because it wins a
comparison it does not win."""
lines[i0:i1+1] = new.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("Rochester subsection rewritten with the corrected, matched comparison")
