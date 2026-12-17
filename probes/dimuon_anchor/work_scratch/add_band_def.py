import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

# 1) first use, in the results section
rep(r"""\noindent\textbf{How this section maps onto the four objectives of the study.}""",
r"""Throughout, ``within $10\%$'' means $\lvert\sigma_{\rm sim}/\sigma_{\rm data}-1\rvert\le
0.10$, the natural reading and the window $[0.90,1.10]$; it is deliberately not the
symmetric-in-log band $\lvert\log(\cdot)\rvert\le\log 1.10$, which is stricter below
unity. Every count in this paper uses the first definition.

\noindent\textbf{How this section maps onto the four objectives of the study.}""",
    "band definition")

# 2) methods
rep(r"""\paragraph{Uncertainty propagation.}""",
r"""\paragraph{Acceptance band.} A slice passes when
$\lvert\sigma_{\rm sim}/\sigma_{\rm data}-1\rvert\le0.10$. The two conventions in
circulation differ only for ratios in $[0.900,0.909]$, where the log-symmetric band
excludes them; the difference is one to three slices depending on the arm
(\texttt{pass\_convention.json}), so the convention is stated rather than assumed.

\paragraph{Uncertainty propagation.}""",
    "methods band")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
