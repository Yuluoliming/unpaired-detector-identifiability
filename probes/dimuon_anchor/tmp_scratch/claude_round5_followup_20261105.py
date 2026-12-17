"""Follow-up to the round-5 DeepSeek pass (Claude, 2026-11-05).

1. The a0 / common-scale degeneracy is exact only for an |eta|-independent constant
   term; at the fitted point the assumed a0(1+s eta^2) form separates them (2.6%).
   Abstract, Fisher paragraph and Discussion now say so instead of claiming a0 is
   only bounded without qualification.
2. Training residuals: the network fits its training cells to 0.47% (median), the
   family misses by 4.1%; the "Neither model fits" sentence was wrong for the network.
   Abstract M3 sentence rewritten accordingly.
3. Abstract: restore "of their values".
4. Soft-core equation split over two lines (was 128.5 pt overfull).
"""
import re
import sys
from pathlib import Path

P = Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s = P.read_text(encoding='utf-8')


def wpat(x):
    return re.escape(re.sub(r'\s+', ' ', x.strip())).replace(r'\ ', r'\s+')


def rep(old, new, tag):
    global s
    m = list(re.finditer(wpat(old), s))
    if len(m) != 1:
        sys.exit('FAIL %s: %d matches' % (tag, len(m)))
    s = s[:m[0].start()] + new + s[m[0].end():]


def counts(t):
    return [t.count(k) for k in (r'\section{', r'\end{document}', r'\begin{figure', r'\begin{table', r'\begin{equation')]


before = counts(s)
rep(r"""$1.7$--$1.9\%$ at two expansion points""",
    r"""$1.7$--$1.9\%$ of their values at two expansion points""", 'abstract of their values')
rep(r"""The widths fix only
$a_0^2+2\sigma_c^2$, where $\sigma_c$ is an event-level scale common to both
muons; with $\sigma_c$ bounded by the narrowest observed width, $a_0$ itself
lies between 0.14\% and 0.91\%.""",
    r"""The widths fix only
$a_0^2+2\sigma_c^2$, where $\sigma_c$ is an event-level scale common to both
muons; only an assumed $|\eta|$ dependence of $a_0$ separates the two, and
without it $a_0$ is bounded only to $0.14$--$0.91\%$.""", 'abstract common mode')
rep(r"""network perform equally (16/20 and 15/20 held-out slices): with this
width-and-peak summary the extra capacity is not used.""",
    r"""network perform equally on the held-out resonances (16/20 and 15/20
slices), although the network fits its own training cells more closely (median
width residual $0.47\%$ against $4.1\%$): the extra capacity does not
transfer.""", 'abstract capacity')
rep(r"""At the fitted point only the $|\eta|$ slope separates them: with
$\sigma_c$ and the slope free, the $a_0$ marginal grows from $0.12\%$ to 2.6\%.
With $\sigma_c<0.64\%$
(Sec.~\ref{sec:discussion}), $a_0$ ranges from 0.14\% to
0.91\% at fixed total width, so $a_0$ itself is bounded rather than
measured, and the $0.17\%$ and $0.12\%$ above are the precision of the
combination.""",
    r"""At the fitted point only the $|\eta|$ slope separates them: with
$\sigma_c$ and the slope free, the $a_0$ marginal grows from $0.12\%$ to
$2.6\%$, but that separation rests entirely on the assumed form
$a_0(1+s\eta^2)$, which misses the 12 training cells by a median $4.1\%$
(Sec.~\ref{sec:benchmark}). For an $|\eta|$-independent constant term and
$\sigma_c<0.64\%$ (Sec.~\ref{sec:discussion}), $a_0$ ranges from $0.14\%$ to
$0.91\%$ at fixed total width, so $a_0$ itself is bounded rather than
measured, and the $0.17\%$ above is the precision of the combination.""", 'fisher common mode')
rep(r"""Neither model fits its own training cells to the anchor precision: with the
training estimator, the median absolute width residual on the 12 training
cells is 0.47\% for the network and 4.1\% for the family, against
a median anchor error of $0.35\%$.""",
    r"""With the training estimator, the network fits its own 12 training cells
close to the anchor precision (median absolute width residual $0.47\%$, against
a median anchor error of $0.35\%$), while the family misses them by a median
$4.1\%$. The family nevertheless does as well on the held-out resonances, so
the network's closer fit does not transfer.""", 'training residuals')
rep(r"""because it is
degenerate with $a_0$, $a_0$ is bounded too.""",
    r"""because it is
degenerate with an $|\eta|$-independent $a_0$, $a_0$ too is only bounded unless
its $|\eta|$ dependence is modelled.""", 'discussion bounded')
rep(r"""while $a_0$ alone is only bounded and the azimuthal smearing is not measured.""",
    r"""while $a_0$ alone is separated from a common scale only through its assumed
$|\eta|$ dependence and the azimuthal smearing is not measured.""", 'discussion survive')
rep(r"""\begin{equation}
w_i=e^{-(m_i-m_{\rm PDG})^2/2h^2},\quad
\mu=\frac{\sum_i w_im_i}{\sum_i w_i},\quad
V=\frac{\sum_i w_i(m_i-\mu)^2}{\sum_i w_i},\quad
\sigma_{\rm soft}=\sqrt{\frac{V h^2}{h^2-V}},
\end{equation}""",
    r"""\begin{equation}
\begin{aligned}
&w_i=e^{-(m_i-m_{\rm PDG})^2/2h^2},\qquad
\mu=\frac{\sum_i w_im_i}{\sum_i w_i},\\
&V=\frac{\sum_i w_i(m_i-\mu)^2}{\sum_i w_i},\qquad
\sigma_{\rm soft}=\sqrt{\frac{V h^2}{h^2-V}},
\end{aligned}
\end{equation}""", 'equation split')
after = counts(s)
if after != before:
    sys.exit('FAIL structure %s -> %s' % (before, after))
with open(P, 'w', encoding='utf-8', newline='\r\n') as fh:
    fh.write(s)
print('OK', after)
