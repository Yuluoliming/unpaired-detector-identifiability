import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

rep(r"""the event-level common mode are not constrained, and the trigger efficiency is""",
r"""the event-level common mode is bounded rather than constrained, and the trigger
efficiency is""",
    "abstract common mode")

rep(r"""inter-component correlations and the event-level common mode are not separately
identified.""",
r"""inter-component correlations are not separately identified, and the event-level
common mode is bounded rather than measured.

The common-mode bound is model independent and worth stating because the model
samples the two muons independently, which is a known misspecification. A common
scale fluctuation of relative size $\sigma_{\rm cm}$ would place a floor at
$\sigma_{\rm cm}$ on the relative mass width; the smallest such width observed in
any usable cell is $0.638\%$, in $\Upsilon(1S)$, so $\sigma_{\rm cm}<0.64\%$
(\texttt{common\_mode\_bound.json}). A two-parameter fit
$\sigma_m/\mu=\sqrt{\sigma_{\rm cm}^2+(a/p_T)^2}$ returns a much larger value, but
it is rejected: $\chi^2/\mathrm{ndf}=4327$ with 38 degrees of freedom, because the
model ignores the $\eta$ dependence that dominates the per-cell width. The bound is
therefore quoted from the data directly, not from a fit.

Against the other budgets --- $5.5\%$ for the tail prior, $3.0\%$ for the training
seed, $0.43\%$ for the median anchor precision --- a common mode below $0.64\%$ is
not the limiting systematic, so treating the muons as independent is a controlled
approximation rather than an unquantified one.""",
    "discussion common mode")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
