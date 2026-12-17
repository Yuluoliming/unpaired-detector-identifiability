import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
old = r"""Three limits are measured rather than argued. (i) A sign flip of the
charge-dependent bias is invisible in the mass spectrum (KS $p=0.860$).
(ii) A 15.6\% change of the tail fraction is likewise invisible. (iii) The
resolution and the width of the truth spectrum are degenerate up to $10^{5}$
pairs and separate at $10^{6}$. The anchors therefore fix only a projection of
the response; we report the remaining degrees of freedom as priors rather than as
measurements."""
new = r"""Three limits are measured rather than argued. (i) A sign flip of the
charge-dependent bias is invisible in the mass spectrum (KS $p=0.860$).
(ii) A 15.6\% change of the tail fraction is likewise invisible. (iii) The
resolution and the width of the truth spectrum are degenerate up to $10^{5}$
pairs and separate at $10^{6}$. The anchors therefore fix only a projection of
the response; we report the remaining degrees of freedom as priors rather than as
measurements.

\subsection{The tail is required and cannot be calibrated here}
\label{sec:tail}

The line shape does contain a candidate measurement of the tail: the
background-subtracted yield beyond $3\sigma$ divided by the yield inside it. For
a pure Gaussian that ratio is $0.271\%$; the ladder used here predicts $0.357\%$
at $f_{\rm tail}=0.02$ and $0.530\%$ at $0.06$. Measured, the ratio is
$-0.71\%\pm0.34\%$ for the $J/\psi$, $-0.60\%\pm1.54\%$ for the $\psi(2S)$ and
$0.00\%\pm0.57\%$ for the $\Upsilon(1S)$ (\texttt{tail\_measurability.json}) ---
no positive tail, and the $J/\psi$ value is $2.1\sigma$ away from zero in the
direction a background over-subtraction would push it.

The measurement is therefore not usable, because it subtracts the fitted
background exactly where the signal is small and the background large. But the
tail cannot simply be dropped either: retraining with $f_{\rm tail}=0$ and
nothing else changed gives $23/36$ slices inside 10\%, against $29/36$ at
$0.06$, and collapses one slice to a ratio of $0.248$
(\texttt{v9\_ftail00/hist\_validation.json}). The reason both statements hold is
that a $1.5\times$ wide component puts only $4.5\%$ of its own events beyond
$3\sigma$ of the core, so the ladder acts mainly as an effective core
\emph{widening} --- which the closure needs --- rather than as a far tail, which
the data exclude.

We therefore keep the tail as a declared systematic rather than a measurement.
Its effect on every quoted width is bounded by the measured sensitivity,
$\pm5.5\%$ on $\sigma_m$, i.e.\ $55\%$ of the $10\%$ tolerance. Calibrating it
would require a track-level resolution study or an external CMS performance
constraint, neither of which is available from this observable."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("tail subsection added")
