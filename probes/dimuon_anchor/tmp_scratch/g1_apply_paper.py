"""Apply the G1 protocol-dependent paper edits (Round 6)."""
import re, sys
from pathlib import Path
P=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
raw=P.read_bytes()
s=raw.decode('utf-8').replace('\r\n','\n')
log=[]
def wpat(x):
    return re.escape(re.sub(r'\s+',' ',x.strip())).replace(r'\ ',r'\s+')
def rep(old,new,tag):
    global s
    m=list(re.finditer(wpat(old),s))
    if len(m)!=1:
        sys.exit('FAIL %s: %d matches'%(tag,len(m)))
    s=s[:m[0].start()]+new+s[m[0].end():]
    log.append(tag)
def counts(t):
    return [t.count(k) for k in (r'\section{',r'\end{document}',r'\begin{figure',r'\begin{table',r'\begin{equation')]
before=counts(s)
# Table I family rows
rep(r"""\textbf{Rochester-inspired family, soft width} & \textbf{5} & \textbf{16/20 (80\%)} & $\mathbf{0.0503}$ & $\mathbf{0.0080}$ \\""",
    r"""\textbf{Rochester-inspired family, soft width} & \textbf{5} & \textbf{16/20 (80\%)} & $\mathbf{0.0571}$ & $\mathbf{0.0079}$ \\""",'table soft')
rep(r"""Rochester-inspired family, histogram width & 5 & 15/20 (75\%) & $0.0581$ & $0.0080$ \\""",
    r"""Rochester-inspired family, histogram width & 5 & 14/20 (70\%) & $0.0519$ & $0.0119$ \\""",'table hist')
# Table caption protocol
rep(r"""closure. The family is shown under both estimators; its histogram row is""",
    r"""closure. The family uses the same 12 training cells, the loss of Eq.~\eqref{eq:loss}, reconstructed-kinematics binning and 1500-pair threshold as the network; its residual mean vanishes by construction, so the mean-residual hinge is inactive. The family is shown under both estimators; its histogram row is""",'table caption')
# Abstract
rep(r"""width residual $0.47\%$ against $4.1\%$""",
    r"""width residual $0.47\%$ against $4.5\%$""",'abstract residual')
# Earlier benchmark cross-reference
rep(r"""which misses the 12 training cells by a median $4.1\%$""",
    r"""which misses the 12 training cells by a median $4.5\%$""",'III A residual')
# III C benchmark numbers
rep(r"""15/20 held-out slices, median $|\log r|$ $0.0503$ against $0.0477$, and mean
$\log^2 r$ $0.0080$ against $0.0074$.""",
    r"""15/20 held-out slices, median $|\log r|$ $0.0571$ against $0.0477$, and mean
$\log^2 r$ $0.0079$ against $0.0074$.""",'III C point estimates')
rep(r"""pass-fraction difference of $-0.05$ with $95\%$ interval
$[-0.35,+0.25]$ and a mean-$\log^2$ difference of $-0.00057$ with interval
$[-0.0088,+0.0067]$; the network is better in $53.5\%$ of resamples, and the
discordant pass counts (5 family-only, 4 network-only) give an exact McNemar
$p=1.0$.""",
    r"""pass-fraction difference of $-0.05$ with $95\%$ interval
$[-0.30,+0.20]$ and a mean-$\log^2$ difference of $-0.00028$ with interval
$[-0.0082,+0.0067]$; the network is better in $49.8\%$ of resamples, and the
discordant pass counts (4 family-only, 3 network-only) give an exact McNemar
$p=1.0$.""",'III C paired soft')
rep(r"""The $14.7\times$ family advantage and $p=0.025$""",
    r"""The $9.9\times$ family advantage and $p=0.023$""",'III C advantage')
rep(r"""The family's histogram row is 15/20
(mean $\log^2$ $0.0080$)""",
    r"""The family's histogram row is 14/20
(mean $\log^2$ $0.0119$)""",'III C family hist')
rep(r"""(11/20 against 15/20) is $-0.20$ with interval $[-0.50,+0.10]$""",
    r"""(11/20 against 14/20) is $-0.15$ with interval $[-0.45,+0.15]$""",'III C hist pass')
rep(r"""favours the family by $+0.1095$
$[+0.010,+0.290]$""",
    r"""favours the family by $+0.1062$
$[+0.0088,+0.282]$""",'III C hist continuous')
rep(r"""$4.1\%$. The family nevertheless""",
    r"""$4.5\%$. The family nevertheless""",'III C residual')
# Methods
rep(r"""$a(\eta)=a_0(1+s\eta^2)$ plus two angular widths, fitted on the same anchors
with the same loss, truth construction and tail budget. It is a
Rochester-\emph{inspired} analytic baseline, not the published CMS tune.""",
    r"""$a(\eta)=a_0(1+s\eta^2)$ plus two angular widths. It is fitted on the same
12 training cells as the network, with the loss of Eq.~\eqref{eq:loss}
(including the peak and mean-residual terms), the same truth construction
and tail budget, binning after smearing on reconstructed $p_T$ and $\eta$,
and the same 1500-pair threshold. Its residual mean is zero by construction,
so the mean-residual hinge contributes nothing. It is a
Rochester-\emph{inspired} analytic baseline, not the published CMS tune.""",'methods analytic')
# Equation and hinge definition
rep(r"""\mathcal{L}=\Big[\log\frac{\sigma_{\rm sim}}{\sigma_{\rm meas}}\Big]^2
+W_\mu\Big[\frac{\mu_{\rm sim}-\mu_{\rm meas}}{s_\mu}\Big]^2,
\qquad W_\mu=1,""",
    r"""\mathcal{L}=\Big[\log\frac{\sigma_{\rm sim}}{\sigma_{\rm meas}}\Big]^2
+W_\mu\Big[\frac{\mu_{\rm sim}-\mu_{\rm meas}}{s_\mu}\Big]^2
+W_{\rm mean}\sum_{j=1}^{2}\sum_{d\in\{a,b,c\}}
\big[(|\bar r_{jd}|-l_d)_+\big]^2,
\qquad W_\mu=1,\ W_{\rm mean}=200,""",'eq hinge')
rep(r"""anchor fit, and $s_\mu=45$~MeV is a fixed peak scale.""",
    r"""anchor fit, and $s_\mu=45$~MeV is a fixed peak scale. The hinge uses the
cell's mean residual for muon $j$ in coordinate $d$, with thresholds
$l_a=0.020$ and $l_b=l_c=0.002$, and $(x)_+=\max(x,0)$.""",'hinge definition')
after=counts(s)
if before!=after:
    sys.exit('structure counts changed: %s -> %s'%(before,after))
P.write_bytes(s.replace('\n','\r\n').encode('utf-8'))
print('applied',len(log),'edits')
print('\n'.join(log))
