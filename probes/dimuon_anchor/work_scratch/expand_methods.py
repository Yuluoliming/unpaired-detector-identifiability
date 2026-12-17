import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.strip() == r"\section{Methods}")
i1 = next(k for k,l in enumerate(lines) if l.startswith(r"\section*{Data and code availability}"))
body = r"""\section{Methods}

\paragraph{Dataset and selection.} The analysis uses the CMS Run2012 double-muon
primary dataset in the open-data release, $61{,}540{,}413$ events. All
opposite-charge muon pairs are formed within each event, giving $74{,}624{,}201$
dimuon pairs stored as 20 compressed shards (3.5~GB) with eleven scalars per pair
($m$, $p_T$, $y$, the two muons' $p_T$, $\eta$, $\phi$ and charge), the event
multiplicity and a stable event identifier. No isolation, no trigger selection and
no offline correction is applied: the sample carries the trigger acceptance
implicitly, and no efficiency model is available from it, because the
data-to-prior ratio used to test one survives in only 5, 17 and 185 events for
$J/\psi$, $\psi(2S)$ and $\Upsilon(1S)$. Same-sign pairs were extracted separately
($54{,}051{,}396$) and serve only the background decomposition of the $Z$ window.

\paragraph{Binning.} Two coordinates define a cell:
$\overline{|\eta|}=\tfrac12(|{\eta_1}|+|{\eta_2}|)$ with edges
$(0,0.6,1.2,1.8,2.4)$ and $\overline{p_T}=\tfrac12(p_{T1}+p_{T2})$ with edges
$(3.5,5,8,15,40,200)$~GeV. These are mean \emph{muon} quantities, not pair
quantities. A cell is usable when the anchor fit succeeds, its relative error is
below 25\%, its peak yield exceeds 200 events and its fitted peak is compatible
with the PDG mass; the last criterion removes seven of the ten $Z$ slices.

\paragraph{Anchor measurement.} In each cell the mass distribution is fitted with a
Gaussian (a Voigt profile for the $Z$) plus a quadratic background
$b_0+b_1d+b_2d^2$, $d=m-m_{\rm centre}$. The quadratic is required: under the $Z$
the Drell--Yan spectrum falls fast enough that a linear background biases the peak
position. The fit returns $\sigma$, $\mu$, their errors, the peak yield and the
background-subtracted yield beyond $3\sigma$.

\paragraph{Pseudo-truth.} The response is trained on truth kinematics built from
the observed pairs. For each pair the two muon four-vectors are boosted into the
pair rest frame, their rest-frame momenta rescaled to the PDG mass, and boosted
back. This preserves the pair $(p_T,y,\phi)$ and the decay angles, and is the exact
inverse of the forward construction: it satisfies a round trip to $10^{-13}$, is
rotation covariant to machine precision, and hits the target mass to $10^{-10}$.
The lab pseudorapidity difference is \emph{not} an inverse and must not be used:
at the median pair $p_T$ of $26$~GeV it splits a pair of $12.595$~GeV muons into
$24.97$ and $0.19$~GeV.

\paragraph{Network.} Four inputs, $\log(p_T)/5$, $\eta$, $|\eta|$ and the charge;
three hidden layers of 96 units with SiLU; five heads producing the weights of a
$K=2$ Gaussian scale mixture over $(a,b,c)=({\Delta}p_T/p_T,\Delta\eta,\Delta\phi)$,
a total tail fraction gated by the cap $f_{\rm tail}$, the component means, one
core scale per event and three correlation factors. Means are bounded as
$\mu_{\max}\tanh(\cdot)$ with $\mu_{\max}=(1.0,0.6,0.6)$; scales as
$\sigma_{\rm lo}+(\sigma_{\rm hi}-\sigma_{\rm lo})\,{\rm sigmoid}(\cdot)$ with
$\sigma_{\rm lo}=(2\times10^{-4},10^{-6},10^{-6})$ and
$\sigma_{\rm hi}=(0.06,0.6,0.6)$; correlations as $0.9\tanh(\cdot)$; the component
scales follow $\sigma_k=\sigma_{\rm core}\,r_k$ with $r=(1.0,1.5)$. Total $20{,}559$
parameters.

\paragraph{Loss.} Per cell
\[
\mathcal{L}=\Big[\log\frac{\sigma_{\rm sim}}{\sigma_{\rm meas}}\Big]^2
+W_\mu\Big[\frac{\mu_{\rm sim}-\mu_{\rm meas}}{\sigma_{\rm meas}}\Big]^2,
\qquad W_\mu=1,
\]
summed over cells whose simulated pair count exceeds $1500$. $\sigma_{\rm sim}$ and
$\mu_{\rm sim}$ are the de-biased core width and peak of the simulated mass
distribution in that cell, computed in a soft window of $3\%$ of the resonance
mass; $\sigma_{\rm meas}$ and $\mu_{\rm meas}$ come from the anchor fit. Cells
whose shape ladder is not clean contribute only the position term.

\paragraph{Fitting.} Adam at $10^{-3}$ with cosine annealing over 900 steps,
$200{,}000$ truth pairs per region, a fixed seed and $f_{\rm tail}=0.06$; the
$J/\psi$ cells alone (12 shape, 3 position) train in 120~s.

\paragraph{Uncertainty propagation.} Each closure ratio carries the quadrature sum
of three terms: the anchor's fit error $\sigma_{\rm err}/\sigma$, the
truth-bootstrap error $1/\sqrt{2N_{\rm eff}}$ with $N_{\rm eff}$ the number of
distinct observed pairs resampled, and the measured $5.5\%$ tail-prior sensitivity
treated as a common mode. The median total is $5.7\%$. Not included: the
training-seed scatter (one seed is used) and the background-model choice for the
$Z$ (the $Z$ lies outside the closure).

\paragraph{Sampling unit.} The pair-level sample is not independent, because one
event can contribute several pairs. Every split and every bootstrap here is at the
level of the event identifier, and the closure is repeated on two disjoint event
halves.

\paragraph{Analytic baseline.} A five-parameter family of Rochester form,
$\sigma_{\rm rel}(p_T,\eta)=\sqrt{a(\eta)^2+(b\,p_T)^2}$ with
$a(\eta)=a_0(1+s\eta^2)$ plus two angular widths, fitted on the same anchors with
the same loss, truth construction and tail budget. It is a Rochester-\emph{inspired}
analytic baseline, not the published CMS tune.

\paragraph{Reproducibility.} Every random source is routed through an explicit
generator, so reruns are bit-identical; a five-check gate covers the physics
kernel, the estimator target practice, the anchor reproduction, the closure and the
throughput.

"""
lines[i0:i1] = body.split("\n")
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print(f"Methods expanded: replaced lines {i0+1}..{i1} with {len(body.splitlines())} lines")
