"""Correct the Z claims: the delivered model DOES use three Z position bins.

The paper states three times that the Z contributes no bin and that the delivered
model is J/psi-only. That was true of the earlier v6 checkpoint. The delivered
checkpoint is v10, whose own fit report lists

    regions ["jpsi","z"], shape_bins_available 13, position_bins_available 3,
    bins_used 15, and three z rows at ipt=4 with real mu targets

so twelve J/psi shape bins and three Z position bins entered the loss. The Z rows
carry no width target (Gamma/sigma = 3.09 forbids it) but they do carry a peak
position, and they are the only anchor information above pT = 40 GeV.

This replaces the three claims with what the artifact shows, and states the
consequence the paper had been avoiding: because the Z peak position is
final-state-radiation biased, that term carries the bias into the high-pT scale.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    # --- scope table row
    (r"""anchor bins computed, not used & 5 $Z$ $|\eta|$ slices (one $p_T$ cell) & data \\""",
     r"""$Z$ position-only bins & 3 slices, all at $p_T\in[40,200]$~GeV & data \\"""),

    # --- the closure-test subsection
    (r"""The training set is the $J/\psi$ anchor table: all 13 anchor bins are
$J/\psi$ and 12 of them enter the loss, while \emph{the $Z$ contributes no bin at all} --- its five $|\eta|$
slices are computed but enter neither the loss nor the truth mixture, because
within one $|\eta|$ slice they all share a single $p_T$ cell.""",
     r"""The training set is the $J/\psi$ anchor table plus three position-only $Z$
slices. Of the 13 available $J/\psi$ bins, 12 enter the loss through the width and
position terms. The $Z$ contributes \emph{no width bin} --- its line width is three
times the resolution it would measure (\S\ref{sec:criterion}) --- but three of its
slices do enter, and only through the peak-position term. They are the only anchor
information above $p_T=40$~GeV, and the stored fit report lists them: twelve
$J/\psi$ bins and three $Z$ bins at $p_T\in[40,200]$~GeV
(\texttt{fit\_report\_v10\_fixedboost.json}). The consequence is stated rather than
hidden: the $Z$ peak position carries the final-state-radiation bias quantified in
\S\ref{sec:zdecomp}, and the position term propagates that bias into the high-$p_T$
scale."""),

    # --- the paragraph that called the model J/psi-only
    (r"""this work said ``$J/\psi$ and $Z$''; the stored fit report
(\texttt{fit\_report\_v6\_ftail06.json}, \texttt{per\_bin}) shows all 12 used
bins in the $J/\psi$ region. We also tested the Z as a scale anchor, which is what the original design""",
     r"""the earlier checkpoint used only $J/\psi$ (\texttt{fit\_report\_v6\_ftail06.json},
all 12 bins in the $J/\psi$ region); the delivered one adds the three $Z$ position
bins described above. We also tested the Z as a scale anchor, which is what the original design"""),

    (r"""The delivered model is therefore
$J/\psi$-only, and we state that rather than the $J/\psi+Z$ of the original plan.""",
     r"""The delivered model therefore uses $J/\psi$ for shape and the $Z$ for
high-$p_T$ position only; it is neither the $J/\psi$-only model of the earlier
checkpoint nor the full $J/\psi+Z$ of the original plan, and the difference is
measured in \S\ref{sec:zablation}."""),

    # --- figure caption
    (r"""The delivered fast simulator, trained on $J/\psi$ anchors only (the $Z$ contributes no fitted bin), applied""",
     r"""The delivered fast simulator, trained on 12 $J/\psi$ shape anchors plus three
$Z$ position bins, applied"""),

    # --- the 38/41 sentence: it is a 5% statement, not an exact one
    (r"""The verifier reproduces 38 of 41 anchor
slices with a ratio of exactly 1.000, so the acceptance estimator is the same
functional that produced the calibration.""",
     r"""An independent re-fit of the same histograms reproduces the anchor widths for
38 of 41 slices within $5\%$, with a median ratio of $1.000$
(\texttt{fit\_consistency.json}), so the acceptance estimator is the same functional
that produced the calibration. The three exceptions are the $Z$ slices, where the
reproduction is off by a factor $1.9$--$2.7$."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} Z and consistency corrections")
