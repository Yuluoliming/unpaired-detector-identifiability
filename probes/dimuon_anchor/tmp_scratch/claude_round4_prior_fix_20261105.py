"""Correct the generator-prior provenance in the new Methods paragraph (Claude, 2026-11-05).

The Z prior in work/zpriors/dimuon_zprior.npz is the MG5_aMC 3.5.8 + Pythia 8.318
sample (code/mc/build_zprior_npz.py: mg5_pythia_z.csv, window 60-120 GeV); the
quarkonia are Pythia 8.318 Onia:all(3S1) with forced mu+mu- decays (zprior_v2.cc).
"""
import re
import sys
from pathlib import Path

P = Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s = P.read_text(encoding='utf-8')


def wpat(x):
    return re.escape(re.sub(r'\s+', ' ', x.strip())).replace(r'\ ', r'\s+')


def rep(old, new):
    global s
    m = list(re.finditer(wpat(old), s))
    if len(m) != 1:
        sys.exit('FAIL %d matches for %r' % (len(m), old[:80]))
    s = s[:m[0].start()] + new + s[m[0].end():]


rep(r"""$Z$ peak position come from \textsc{Pythia}~8.318: quarkonia from its
minimum-bias onia production with the decays forced to $\mu^+\mu^-$, and
$Z/\gamma^*\to\mu^+\mu^-$ from single-boson production with
$60<\hat m<120$~GeV.""",
    r"""$Z$ peak position come from generator samples: quarkonia from the $^3S_1$
onia processes of \textsc{Pythia}~8.318 \cite{pythia83} with the decays forced
to $\mu^+\mu^-$, and $Z\to\mu^+\mu^-$ from a \textsc{MadGraph5\_aMC@NLO}
\cite{mg5amc} matrix element showered by \textsc{Pythia} and kept within
$60<m_{\mu\mu}<120$~GeV.""")
rep(r"""\end{thebibliography}""", r"""\bibitem{pythia83} C.~Bierlich \emph{et al.}, \textquotedblleft{}A comprehensive guide to the
physics and usage of PYTHIA 8.3\textquotedblright{}, SciPost Phys.\ Codebases \textbf{8} (2022),
arXiv:2203.11601.

\bibitem{mg5amc} J.~Alwall \emph{et al.}, \textquotedblleft{}The automated computation of
tree-level and next-to-leading order differential cross sections, and their
matching to parton shower simulations\textquotedblright{}, JHEP \textbf{07} (2014) 079,
arXiv:1405.0301.

\end{thebibliography}""")
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh:
    fh.write(s)
print('OK prior provenance')
