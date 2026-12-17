import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

rep(r"""its overall level, and it is the response's $\eta$ slope that this data set
constrains least well:""",
r"""its overall level. This was initially read as a deficit in the response's $\eta$
slope; \S\ref{sec:twotruth} measures that reading and rejects it, because the slope
flips sign with the truth route. What does hold is that""",
    "round3 eta claim")

rep(r"""What can be quoted with meaning is the per-slice ratio and its uncertainty, and
the systematic pattern in $|\eta|$: the model is systematically narrow for
$|\eta|<1.2$ and systematically wide for $|\eta|>1.8$. That pattern is stable
across the split, unlike the count.""",
r"""What can be quoted with meaning is the per-slice ratio and its uncertainty. The
$|\eta|$ trend of that ratio is stable across event halves of the same truth route
but not across truth routes (\S\ref{sec:twotruth}), so it is a property of the
closure construction rather than of the response, and this paper does not attribute
it to the response.""",
    "heldout eta claim")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
