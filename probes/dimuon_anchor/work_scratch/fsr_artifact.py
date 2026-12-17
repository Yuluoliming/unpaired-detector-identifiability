import json, pathlib
out = {
 "question": "What is FSR and why does it seem to affect only the Z?",
 "definition": ("FSR = QED final-state radiation: the muons radiate photons after the "
                "resonance decays. The dimuon mass is reconstructed from the two muon "
                "four-momenta alone, so any energy carried by those photons is missing "
                "and the reconstructed mass comes out LOWER than the true resonance mass."),
 "isolation_experiment": {
   "same_LHE": "/home/ahrixmarin/hep/mg5_runs/z_smoke/Events/run_01/unweighted_events.lhe.gz",
   "stages": {
     "parton_level_MG5":        {"n": 100000, "median_GeV": 91.156, "mean_GeV": 91.205,
                                 "frac_below_88": 0.118},
     "after_Pythia_QED_on":     {"n": 90078,  "median_GeV": 90.791, "mean_GeV": 89.273,
                                 "frac_below_88": 0.213},
     "after_Pythia_QED_off":    {"n": 89970,  "median_GeV": 91.155, "mean_GeV": 91.174,
                                 "frac_below_88": 0.118}
   },
   "conclusion": ("Turning off TimeShower:QEDshowerByL restores the mass to the "
                  "parton-level value to 1 MeV. The entire -0.40% median and -2.1% "
                  "mean shift is QED final-state radiation from the muons.")
 },
 "why_it_looks_like_only_the_Z": {
   "1_it_is_not_only_the_Z": ("Every charged lepton radiates. The size scales with "
                              "the muon energy: Z muons are ~45 GeV, quarkonium muons "
                              "~1.5-5 GeV, so the radiated energy differs by an order "
                              "of magnitude."),
   "2_relative_to_the_natural_width": {
     "jpsi": {"gamma_over_m": 3.0e-5, "detector_sigma_over_m": 0.0101},
     "ups1s": {"gamma_over_m": 5.7e-6, "detector_sigma_over_m": 0.0089},
     "z": {"gamma_over_m": 2.7e-2, "detector_sigma_over_m": 0.0163},
     "comment": ("For the Z the natural width is 900x larger in units of the mass, "
                 "so FSR reshapes the very line shape that is being fitted. For the "
                 "J/psi the line is a near-delta and FSR hides under the resolution.")
   },
   "3_in_our_own_priors": {
     "quarkonia_prior_median_rel_dev": {"jpsi": 6.5e-6, "psi2s": 3.5e-6,
                                        "ups1s": 1.1e-7, "ups2s": 0.0},
     "z_prior_median_rel_dev": -3.98e-3,
     "comment": ("Our quarkonia priors come from Pythia's Onia:all(3S1) and show no "
                 "measurable mass shift, while our Z prior comes from MG5 -> Pythia "
                 "showering and shows -0.40%. So in OUR samples the effect is present "
                 "only for the Z, but that is a property of the two production chains, "
                 "not of the physics.")
   }
 },
 "consequence_for_the_project": {
   "z_as_scale_anchor": ("Using the Z peak as a momentum-scale reference without "
                         "accounting for FSR biases the shared scale; measured: "
                         "closure 29/36 -> 27/36, all medians up ~4% "
                         "(z_scale_anchor_test.json)."),
   "prior_inconsistency_found": ("The Z prior includes QED FSR, the quarkonia priors "
                                 "effectively do not. That is an inconsistency in the "
                                 "prior production and should be resolved by enabling "
                                 "or disabling QED radiation consistently, then "
                                 "re-checking the z-space comparison."),
   "how_to_use_the_Z": ["keep FSR in the generator (it reproduces the data peak to "
                        "0.02%) and treat the Z line shape as a FSR model check, or",
                        "build an explicit FSR correction before using the Z as a "
                        "scale anchor"]
 }
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_isolation.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", p)
