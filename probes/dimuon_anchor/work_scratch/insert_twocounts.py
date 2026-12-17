import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith("What can be quoted with meaning is the per-slice ratio"))
new = r"""Each slice also carries a measured uncertainty, and it is large enough to change
the reading: the quadrature sum of the anchor fit error, the truth-bootstrap error
and the $5.5\%$ tail-prior sensitivity has a median of $5.7\%$
(\texttt{closure\_uncertainties.json}), so the fixed $10\%$ band is narrower than
$2\sigma$. By that criterion $28$ of the 36 slices are consistent with unity,
against $22$ inside the band. The band is an acceptance criterion; the $2\sigma$
count is the measured statement. Neither is precise: the slices share the tail
systematic and so move together.

What can be quoted with meaning is the per-slice ratio and its uncertainty, and
the systematic pattern in $|\eta|$: the model is systematically narrow for
$|\eta|<1.2$ and systematically wide for $|\eta|>1.8$. That pattern is stable
across the split, unlike the count.""".split("\n")
lines[i:i+4] = new
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("two-count statement inserted into the held-out subsection")
