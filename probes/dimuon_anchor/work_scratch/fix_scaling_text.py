import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

rep(r"""the floor. Third, there is a floor at $2.0\times10^{-4}$ set by the $1\%$ anchor
precision, not by the number of cells: adding cells past $\sim$12 buys almost
nothing, because the limiting quantity is how well each anchor width is measured.""",
r"""the floor. Third, there is a floor at $2.1\times10^{-4}$ set by the measured
per-cell anchor precision --- median $0.43\%$, range $0.17$--$3.6\%$ --- and not by
the number of cells: adding cells past $\sim$12 buys almost nothing, because the
limiting quantity is how well each anchor width is measured. With the measured
errors the Jacobian condition number is $248$, against $96$ under a flat $1\%$
assumption, so the forward cells are what worsen the conditioning.""",
    "scaling floor text")

rep(r"""median. The dotted line is the floor implied by the $1\%$ per-cell anchor
precision.""",
r"""median. The dotted line is the floor implied by the measured per-cell anchor
precision (median $0.43\%$).""",
    "figure caption floor")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
