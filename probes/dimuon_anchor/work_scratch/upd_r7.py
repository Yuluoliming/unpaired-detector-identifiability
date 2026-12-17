import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

# caption: state the error bars and the 2-sigma count
rep(r"""band is the $\pm10\%$ acceptance. $\psi(2S)$ and $\Upsilon(1S)$ are blocked from
the training set by a code-level guard, so their bands are genuine
extrapolations rather than in-sample fits. The held-out $\Upsilon(1S)$ median
ratio is $1.005$ (5 of 10 slices inside 10\%).}""",
r"""band is the $\pm10\%$ acceptance. $\psi(2S)$ and $\Upsilon(1S)$ are blocked from
the training set by a code-level guard, so their bands are genuine
extrapolations rather than in-sample fits. Error bars are the quadrature sum of
the anchor's fit error, the truth-bootstrap error and the measured $5.5\%$
tail-prior sensitivity (\S\ref{sec:tail}); the median total is $5.7\%$, so the
fixed band is narrower than $2\sigma$ and only $22/36$ slices fall inside it while
$28/36$ are consistent with unity at $2\sigma$. The held-out $\Upsilon(1S)$ median
ratio is $1.005$ (5 of 10 slices inside 10\%).}""",
    "extrap caption")

# body: report the two counts
rep(r"""The counts agree; the \emph{failure patterns} do not.""",
r"""On the per-slice uncertainties of Fig.~\ref{fig:extrap} --- median $5.7\%$,
dominated by the tail prior --- $28$ of the 36 slices are consistent with unity at
$2\sigma$, against $22$ inside the fixed $10\%$ band. The band is an acceptance
criterion; the $2\sigma$ count is the measured statement. Neither is precise: the
slices share the tail systematic, so they move together.

The counts agree; the \emph{failure patterns} do not.""",
    "two counts body")

# info-budget scoping, abstract
rep(r"""information requirement --- with a 32-parameter response family, 512 paired
events halve the no-pair width error and $1.6\times10^{4}$ reduce it to 2.1\% ---""",
r"""information requirement \emph{for a separate 32-parameter synthetic response
family}: 512 paired events halve that family's no-pair width error and
$1.6\times10^{4}$ reduce it to 2.1\%. That budget is not a requirement of the
anchor-only method above, which uses no paired events at all ---""",
    "info budget abstract")

# info-budget scoping, body
rep(r"""Figure~\ref{fig:budget} gives the information-budget curve for a 32-parameter""",
r"""Figure~\ref{fig:budget} is a controlled synthetic experiment and should be read
as one. It does not measure the sample requirement of the anchor-only method above
(which uses no paired events); it measures how quickly an external paired sample
would improve a \emph{32-parameter} response family, and the baseline in it is the
no-pair width error of that family. With that scope,
the curve is for a 32-parameter""",
    "info budget body")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
