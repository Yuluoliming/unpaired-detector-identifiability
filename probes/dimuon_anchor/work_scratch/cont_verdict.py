import json, pathlib
out = {
 "what_was_done": "generated the Drell-Yan continuum with MG5 (p p > mu+ mu- / z, 50-120 GeV, "
                  "sigma = 68.3 pb, 120k events), showered it with Pythia (107,194 pairs), and "
                  "stored it as a SEPARATE labelled component (work/zpriors/continuum_z.csv), "
                  "never mixed into the signal file",
 "first_decomposition": {
   "window_GeV": [70, 112], "n_data": 4111453,
   "signal_frac": 0.748, "continuum_frac": 0.204, "comb_frac": 0.048,
   "S_over_B": 2.97,
   "old_polynomial_answer": {"S_over_B": 0.002,
                             "comment": "the quadratic absorbed the Z itself plus the DY"}
 },
 "robustness": {
   "window_scan_signal_frac": {"70-112": 0.748, "60-130": 0.659, "80-105": 0.774,
                               "85-98": 0.701, "75-110": 0.774},
   "window_scan_S_over_B": {"70-112": 2.97, "60-130": 1.93, "80-105": 3.43,
                            "85-98": 2.34, "75-110": 3.42},
   "smearing_scan_signal_frac": {"0.4": 0.752, "0.6": 0.757, "0.807": 0.763,
                                 "1.0": 0.770, "1.3": 0.780},
   "chi2_ndf_range": [238, 3452],
   "negative_fractions_seen": [-0.017, -0.089]
 },
 "what_is_established": [
   "REFUTED: 'the Z window is background dominated, S/B = 0.03, signal and background "
   "cannot be separated'. That was the quadratic background's answer. With a physical "
   "DY template the signal fraction is never below 66% in ANY of the five windows or "
   "the five smearings tried.",
   "The polynomial was not estimating a background -- it was describing the Z peak "
   "itself as background, because over a 40 GeV window a quadratic can mimic a broad "
   "Breit-Wigner.",
   "A DY continuum of 68.3 pb exists and accounts for a substantial, modelable fraction "
   "of the window."
 ],
 "what_is_NOT_established": [
   "the precise fractions: chi2/ndf is 238-3452, i.e. the two templates plus a flat "
   "term do NOT describe the data shape. Two windows even return negative combinatorial "
   "fractions, which is unphysical.",
   "the required template smearing keeps improving up to 1.3 GeV (chi2/ndf 2098 -> 238), "
   "higher than the measured 0.8 GeV resolution, which points at the DY TEMPLATE being "
   "inadequate (LO, nn23lo1, truth level) rather than at the data.",
   "therefore S/B ~ 2-3 is INDICATIVE, not a measurement"
 ],
 "why_this_matters_for_the_Z": [
   "the earlier reason given for excluding the Z ('signal and background cannot be "
   "separated, S/B = 0.03') is WITHDRAWN",
   "the Gamma/sigma = 3.09 criterion is UNCHANGED: it is a separate, real limit on using "
   "the Z as a RESOLUTION anchor",
   "so the Z is usable as a SHAPE constraint (as the neighbour project does), not as a "
   "resolution anchor"
 ],
 "next_step_to_make_the_fraction_quotable": [
   "an NLO or at least a well-tuned DY template (the current one is LO with the built-in "
   "nn23lo1 set), smeared with the measured resolution rather than fitted for it",
   "match the template to the data's reconstruction-level acceptance, not just the "
   "generator-level fiducial",
   "then the mixture fraction becomes a declared parameter fitted from sidebands, as the "
   "neighbour's method prescribes"
 ]
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/continuum_decomposition_verdict.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)
