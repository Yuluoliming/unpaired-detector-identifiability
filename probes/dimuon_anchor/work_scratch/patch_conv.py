import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

rep(r"""The two routes close $22/36$ and $20/36$ respectively, so the headline count does
not depend on which truth is used.""",
r"""Both routes close $22/36$, so the headline count does not depend on which truth is
used at all.""", "routes totals")

rep(r"""truth is better on $J/\psi$ ($12/16$ against $9/16$) and on $\Upsilon(1S)$ ($5/10$
against $3/10$), the prior-derived truth is better on $\psi(2S)$ ($8/10$ against
$5/10$).""",
r"""truth is better on $J/\psi$ ($12/16$ against $11/16$) and on $\Upsilon(1S)$ ($5/10$
against $3/10$), the prior-derived truth is better on $\psi(2S)$ ($8/10$ against
$5/10$).""", "routes per-region")

rep(r"""routes agree to $22/36$ against $20/36$.""",
r"""routes both give $22/36$.""", "routes closing")

rep(r"""is. Three seeds, identical in every other respect, give $22$, $19$ and $20$ of 36
slices and a per-cell ratio scatter of $3.0\%$ in the median cell, with one cell
moving by $74\%$ (\texttt{seed\_scatter.json}). The seed is therefore
worth about $\pm1.5$ slices: smaller than the reference fluctuation's $\pm8$ and smaller than""",
r"""is. Three seeds, identical in every other respect, give $22$, $20$ and $20$ of 36
slices and a per-cell ratio scatter of $4.1\%$ in the median cell
(\texttt{seed\_scatter.json}). The seed is therefore
worth about $\pm1$ slice: smaller than the reference fluctuation's $\pm8$ and smaller than""",
    "seed numbers")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
