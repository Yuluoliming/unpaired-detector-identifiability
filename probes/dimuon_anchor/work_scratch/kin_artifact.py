import json, pathlib
out = {
 "question": ("Training only on low-mass resonances (J/psi, psi(2S), Upsilon(1S)) "
              "-- does the method weaken because there is no wide mass coverage "
              "(3.09-91 GeV)?"),
 "short_answer": ("Mass coverage is not what is missing: the response network has no "
                  "mass input at all. What is missing is KINEMATIC coverage in muon pT."),
 "model_inputs": ["log(pT)", "eta", "charge"],
 "model_inputs_note": "the dimuon mass never enters NeuralResponse",
 "measured_coverage": {
   "jpsi":   {"mu_pt_p16": 7.53,  "p50": 12.67, "p84": 19.77, "frac_pt_gt_40": 0.0126},
   "psi2s":  {"mu_pt_p16": 5.34,  "p50": 10.79, "p84": 20.01, "frac_pt_gt_40": None},
   "ups1s":  {"mu_pt_p16": 4.75,  "p50": 9.41,  "p84": 18.08, "frac_pt_gt_40": 0.0196},
   "z":      {"mu_pt_p16": 27.26, "p50": 39.89, "p84": 48.62, "frac_pt_gt_40": 0.4959}
 },
 "anchor_pt_edges_GeV": [3.5, 5.0, 8.0, 15.0, 40.0, 200.0],
 "findings": {
   "1_three_resonances_are_one_kinematic_regime":
     "J/psi, psi(2S) and Upsilon(1S) all sit at muon pT 5-20 GeV. Training on three "
     "masses does NOT give three independent kinematic anchors; it gives one "
     "kinematic region sampled at three masses.",
   "2_the_response_above_40_GeV_is_unanchored":
     "Every anchor cell above muon pT 40 GeV (the last PT_EDGES bin) is populated by "
     "the Z alone: 49.6% of Z muons are there against 1.3% of J/psi muons. That cell "
     "is the only one with real high-pT information and it is not in the loss.",
   "3_what_this_does_and_does_not_weaken": {
     "not_weakened": ("the Upsilon(1S) mass extrapolation -- Upsilon muons "
                      "(p16 4.8, p84 18.1 GeV) lie inside the J/psi-anchored pT "
                      "range, which is why that closure works (7/10, median 1.004)"),
     "genuinely_weakened": ("anything at high muon pT: the Z itself, boosted J/psi, "
                            "and any high-energy application. There the model is "
                            "extrapolating in pT with zero anchor data.")
   },
   "4_why_adding_the_Z_hurt":
     "The response is a single shared trunk conditioned on (log pT, eta, q). A "
     "constraint at muon pT 40-200 GeV cannot be satisfied without moving the "
     "response at 5-20 GeV, because nothing in the parameterisation decouples them. "
     "That is why every Z attempt degraded the quarkonia closure."
 },
 "claim_that_is_NOT_supported": ("'the response is universal between 3 and 91 GeV'. "
                                 "We have anchors at three masses but only ONE pT "
                                 "regime; the mass span is not the relevant axis."),
 "correct_statement": ("the method delivers a validated response for muon "
                       "pT 3.5-40 GeV, calibrated on three narrow resonances; above "
                       "40 GeV it is an untested pT extrapolation"),
 "how_to_widen_it": [
   "the Z is the only resonance in this spectrum whose muons reach 40-200 GeV",
   "to use it, the response needs pT-dependent flexibility (or a separate high-pT "
   "normalisation) so the high-pT constraint does not drag the low-pT response",
   "alternatively, anchor high pT with a different observable that does not depend "
   "on the Z's FSR-shifted peak (e.g. the pT-balance of the muon pair against jets)"
 ]
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kinematic_coverage.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)
