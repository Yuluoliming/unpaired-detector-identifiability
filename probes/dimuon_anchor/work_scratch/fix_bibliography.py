"""Correct three bibliography entries that were wrong or unfinished.

1. badger2021 cited "Fermion propagator in a rotating environment" for a calorimeter
   simulation comparison. The BADGER reference is Buhmann et al., Comput. Softw.
   Big Sci. 5(1) 13 (2021).
2. delaigle2016 gave the wrong co-author and no venue. The paper is Delaigle & Hall,
   JRSS-B 78(1) 231-252 (2016).
3. anm was "see docs/lit", which is not a bibliographic entry. It is Peters, Mooij,
   Janzing, Scholkopf, JMLR 15 (2014) 2009-2053.

The surrounding in-text claim is tightened at the same time: the additive-noise
result is about conditions on the noise, not specifically homoscedasticity.
"""
import pathlib
import sys

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""\bibitem{badger2021} J.~B.~G.~Almeida \emph{et al.}, ``Fermion propagator in a rotating environment'',
Phys.\ Rev.\ D 103, 076021 (2021) --- cited here only for the analytic-baseline
comparison of detector-response parameterisations.""",
     r"""\bibitem{badger2021} E.~Buhmann, S.~Diefenbacher, E.~Eren, F.~Gaede, G.~Kasieczka,
A.~Korol, K.~Kr{\"u}ger, ``Getting High: High Fidelity Simulation of High Granularity
Calorimeters with High Speed'', Comput.\ Softw.\ Big Sci.\ 5(1), 13 (2021),
arXiv:2005.05334 (BADGER)."""),

    (r"""\bibitem{delaigle2016} A.~Delaigle, A.~Meister, \emph{Nonparametric blind deconvolution} (2016).""",
     r"""\bibitem{delaigle2016} A.~Delaigle, P.~Hall, ``Methodology for non-parametric
deconvolution when the error distribution is unknown'', J.\ R.\ Stat.\ Soc.\ B 78(1),
231--252 (2016), doi:10.1111/rssb.12109."""),

    (r"""\bibitem{anm} Additive-noise-model identifiability theorems; see \texttt{docs/lit}.""",
     r"""\bibitem{anm} J.~Peters, J.~M.~Mooij, D.~Janzing, B.~Sch{\"o}lkopf, ``Causal discovery
with continuous additive noise models'', J.\ Mach.\ Learn.\ Res.\ 15, 2009--2053 (2014)."""),

    # the in-text claim: ANM identifiability rests on conditions on the noise that a
    # detector violates, not on homoscedasticity alone
    (r"""\citep{delaigle2016}, and additive-noise identifiability theorems
assume homoscedasticity \citep{anm}, which a detector violates by construction.""",
     r"""\citep{delaigle2016}, and generic identifiability of additive-noise models rests on
conditions on the noise that a detector violates by construction \citep{anm}."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} bibliography fixes")
