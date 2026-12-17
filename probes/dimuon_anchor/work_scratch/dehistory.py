import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

# 1 abstract: drop the revision-history clause
rep(r"""What that fixes is not the individual resolutions. An earlier version reported a
$0.87\%$ width agreement for a factor-2 momentum change as an identifiability
boundary; that used one inclusive width and is superseded, and the identified
quantity is a projection of the response;""",
r"""What that fixes is not the individual resolutions, and the identified quantity is
a projection of the response;""", "abstract history")

# 2 OTUS
rep(r"""Earlier drafts of this work described OTUS as training on simulated
pairs; that was wrong. Neither OTUS nor the other transport models is the""",
r"""OTUS trains on unlabelled data rather than on simulated pairs, so it does not
supply the paired information used here. Neither OTUS nor the other transport models is the""",
    "otus history")

# 3 the pT-slice paragraph
rep(r"""within one $|\eta|$ slice they all share a single $p_T$ cell. Earlier drafts of""",
r"""within one $|\eta|$ slice they all share a single $p_T$ cell.""",
    "pt slice history")

# 4 the boostfix method statement
rep(r"""inverse Lorentz boost, a mass rescaling, and a forward boost. An earlier version
of this work instead used the lab pseudorapidity difference,
$\eta^*=(\eta_1-\eta_2)/2$ and $\phi^*=\phi_1-\phi_{\rm pair}$, which is only the
rest-frame direction when the pair has no transverse boost.""",
r"""inverse Lorentz boost, a mass rescaling, and a forward boost. The lab
pseudorapidity difference, $\eta^*=(\eta_1-\eta_2)/2$ with
$\phi^*=\phi_1-\phi_{\rm pair}$, is \emph{not} a valid inverse: it equals the
rest-frame direction only when the pair has no transverse boost.""",
    "boostfix history")

rep(r"""\emph{lower} than those of earlier drafts, and the difference is the size of the
defect.""", r"""the values these definitions give.""", "boostfix tail")

# 5 trigger-efficiency paragraph
rep(r"""own spectrum with the trigger. Earlier drafts of this work reported those KS""",
r"""own spectrum with the trigger. Those KS values are not usable.""",
    "efficiency history")

rep(r"""attribution was wrong --- the sample is simply too small. We therefore do not""",
r"""The sample is simply too small for that attribution. We therefore do not""",
    "efficiency history 2")

# 6 fisher paragraph
rep(r"""The result is quantitative and \emph{weaker} than an earlier version of this work
claimed. The Jacobian has condition number $113$""",
r"""The result is quantitative. The Jacobian has condition number $113$""",
    "fisher history")

rep(r"""(\texttt{fisher\_rank\_verdict.json}). An earlier draft reported instead that a
factor-2 change in the per-muon momentum error leaves a single \emph{inclusive}
central width unchanged to $0.87\%$; that comparison used one number where the
data offer twenty, and is superseded.""",
r"""(\texttt{fisher\_rank\_verdict.json}). A single inclusive central width does not
support this statement: one number cannot separate what twenty conditional
spectra partially can.""",
    "fisher history 2")

# 7 the figure caption
rep(r"""\caption{The single-inclusive-width comparison that an earlier draft used to
argue a factor-2 degeneracy: mass core width against an azimuthal smearing at a""",
r"""\caption{A single-inclusive-width comparison: mass core width against an azimuthal
smearing at a""",
    "figure caption history")

# 8 the five "superseded inverse boost" caveats -> neutral wording
s = s.replace("This comparison was computed with the superseded inverse boost "
              "(\\S\\ref{sec:boostfix}) and is not yet re-derived; no number from it is "
              "quoted here.",
              "This comparison was not re-derived after the reconstruction of "
              "\\S\\ref{sec:boostfix} was corrected, so no number from it is quoted.")
s = s.replace("That comparison was computed with the superseded inverse boost "
              "(\\S\\ref{sec:boostfix}); both arms are being re-derived and no ranking is "
              "claimed here.",
              "That comparison was not re-derived after the reconstruction was corrected "
              "(\\S\\ref{sec:boostfix}), so no ranking is claimed here.")
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
print("  remaining 'superseded':", s.count("superseded"))
