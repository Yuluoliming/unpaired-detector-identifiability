import pathlib, json
# record the resolution-curve analysis
out = {
 "mechanism": ("A muon momentum resolution behaves as sigma/pT = a (+) b*pT: multiple "
               "scattering dominates below ~10 GeV (falls with pT), curvature "
               "measurement dominates above (rises with pT). The curve therefore has a "
               "MINIMUM around 10-20 GeV, which is exactly where all three quarkonium "
               "anchors live."),
 "measured_data_trend": {
   "pair_pt_3.5-5": 35.8, "pair_pt_5-8": 35.7, "pair_pt_8-15": 37.3,
   "pair_pt_15-40": 39.6,
   "units": "MeV, median sigma_data over the anchor slices",
   "change": "1.11x across pair pT 4-28 GeV -- essentially flat"
 },
 "model_prediction": {
   "sd_a_pct_vs_pt": {"3.5": 0.893, "5": 0.903, "8": 0.896, "12": 0.901,
                      "18": 0.917, "25": 0.922, "35": 0.922, "45": 0.920,
                      "60": 0.915, "80": 0.925, "100": 0.924},
   "change": "1.04x across pT 3.5-100 GeV -- flat"
 },
 "expected_at_100_GeV": {
   "value": "~1.6% (curvature term b*pT ~ 1.5% added in quadrature to ~0.6%)",
   "status": "EXPECTATION from the standard parameterisation, NOT a measurement "
             "from this data set -- no anchor reaches 100 GeV",
   "consequence": "the extrapolation plausibly underestimates the resolution by ~2x"
 },
 "why_the_Z_cannot_fix_it": ("The Z's muons (median 39.9 GeV, 49.6% above 40 GeV) are "
                             "the only ones on the rising side of the curve, and its "
                             "Gamma/sigma = 3.09 makes that side unobservable."),
 "why_more_resonances_do_not_help": ("Adding more quarkonium states does not widen the "
                                     "coverage: they all sit in the same pT valley, "
                                     "where the curve is flat and carries no slope "
                                     "information."),
 "bottom_line": ("The high-pT failure is not a data-volume problem. It is that the "
                 "anchors occupy the FLATTEST part of the resolution curve, so the "
                 "slope -- the only thing that would let the model extrapolate -- is "
                 "not in the training data at all.")
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/resolution_curve_mechanism.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)

# add a compact paragraph to the paper
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = q.read_text(encoding="utf-8")
anchor = r"""The consequence is a boundary that belongs to the data rather than to the analysis:"""
add = r"""The physical reason the high-$p_T$ side is special is that the muon momentum
resolution behaves as $\sigma(p_T)/p_T = a\oplus b\,p_T$: multiple scattering
dominates below $\sim10$~GeV and falls with $p_T$, curvature measurement dominates
above and rises. The curve therefore has a \emph{minimum} around
$10$--$20$~GeV --- precisely where all three quarkonium anchors sit. Measured on
our own anchors, the resolution rises by only $1.11\times$ across a factor seven in
pair $p_T$ ($35.7\to39.6$~MeV from 4 to 28~GeV), and the delivered model duly
predicts an almost flat single-muon resolution, $0.89\%\to0.92\%$ from 3.5 to
100~GeV (\texttt{resolution\_curve\_mechanism.json}). A flat extrapolation is
right where it was fitted and almost certainly wrong above: the curvature term
alone would contribute $\sim1.5\%$ at $100$~GeV. The slope that would let the
model extrapolate is simply not in the training data, because the anchors sit in
the valley of the curve. That is why the high-$p_T$ limitation cannot be removed
by adding resonances --- additional quarkonium states lie in the same valley.

""" + anchor
assert anchor in s
s = s.replace(anchor, add, 1)
q.write_text(s, encoding="utf-8", newline="\n")
print("paper paragraph added")
