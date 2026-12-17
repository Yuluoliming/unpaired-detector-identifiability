import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith("That pattern is diagnostic rather than disappointing."))
i1 = next(k for k,l in enumerate(lines) if k > i0 and "reference fluctuation of" in l)
new = r"""That pattern is not what it first looks like. Fitting
$\log(\sigma_{\rm sim}/\sigma_{\rm data})$ against $|\eta|$ across the 36 cells
gives $+0.065\pm0.022$ for the data-derived truth ($+3.0\sigma$) and
$-0.056\pm0.020$ for the prior-derived one ($-2.8\sigma$): the two routes have
\emph{opposite} $|\eta|$ slopes, differing at $4.1\sigma$
(\texttt{eta\_slope.json}).

If the residual were a property of the response, both routes would see the same
slope --- they sample the same grid of cells. They do not. The closure therefore
does not measure the response alone; it measures the response applied to a
particular truth ensemble, and the two ensembles differ. Two consequences follow,
and they are both restrictions on what may be claimed.

The per-cell pattern cannot be used to locate the error in the response. An earlier
reading of this work attributed the residual to the $|\eta|$ slope of the response;
that reading is rejected by the measurement above.

And the cell count, already carrying $\pm8$ slices from the reference
fluctuation and $\pm2$ from the truth route, is not a measurement of model quality
in any cell-resolved sense. What survives is the aggregate: two independent truth
routes agree to $22/36$ against $20/36$."""
lines[i0:i1+1] = new.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("eta-slope reading replaced with the measured (and opposite) slopes")
