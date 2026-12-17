import json, pathlib
import numpy as np
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank.json").read_text(encoding="utf-8"))
ev = np.array(d["fisher_eigenvalues"]); names = d["parameters"]; th = np.array(d["theta_truth"])
# rebuild the eigenvector matrix from the stored strongest/weakest is not enough;
# recompute sigma_k = 1/sqrt(lambda_k) as the uncertainty along each eigen-direction
sig_k = 1.0/np.sqrt(np.maximum(ev, 1e-30))
print("parameter-space uncertainty per eigen-direction")
print(f"{'k':>2} {'sqrt(lambda)':>14} {'sigma_k':>12} {'vs a0=9.0e-3':>14} {'vs s_phi=1.0e-4':>17}")
for k in range(len(ev)):
    print(f"{k:>2} {np.sqrt(ev[k]):14.4e} {sig_k[k]:12.4e} {sig_k[k]/th[0]:14.3e} {sig_k[k]/th[3]:17.3e}")
print()
print("reading: sigma_k is the 1-sigma uncertainty along eigenvector k.")
print("  eigen 0 (strongest) constrains its combination to ~2e-6, i.e. 0.02% of a0")
print("  eigen 3 (weakest)  constrains its combination to ~2e-4, i.e. about 2x s_phi")
print()
print("the ratio between the best and worst constrained DIRECTION is:")
print(f"  {sig_k[-1]/sig_k[0]:.1f}x  (not a degeneracy -- a 113x Jacobian condition number)")
print()
out = {
 "eigenvalues": ev.tolist(), "sigma_per_direction": sig_k.tolist(),
 "parameter_values": dict(zip(names, th.tolist())),
 "weakest_direction": d["weakest_direction"],
 "strongest_direction": d["strongest_direction"],
 "condition_number": d["condition_number"],
 "verdict": {
   "the_old_claim_is_withdrawn": (
     "the previous identifiability test compared ONE inclusive central width and "
     "concluded a factor-2 momentum-resolution change was invisible. With 20 "
     "conditional mass spectra the Jacobian has condition number 113, not a null "
     "direction, so that conclusion does not survive the multi-cell analysis."),
   "the_correct_statement": (
     "the conditional spectra DO constrain all four response parameters. The weakest "
     "combination is constrained about 100x worse than the strongest, and its 1-sigma "
     "uncertainty (~2e-4) is of the same order as the angular smearing itself (1e-4) "
     "and about half the curvature term b (3.3e-4). So the degeneracy is a "
     "LARGE-UNCERTAINTY direction, not an unconstrained one."),
   "what_this_means_for_the_paper": (
     "the 'identifiability boundary' contribution must be restated: the boundary is "
     "quantitative (a poorly-constrained direction with a known size), not a claim "
     "that the mass spectra cannot separate momentum from angular resolution at all."),
   "caveat": ("the per-cell uncertainty was taken as a flat 1%; using the measured "
              "per-cell anchor errors (0.3% in the barrel, several % at large |eta|) "
              "would tighten the barrel cells and loosen the forward ones")
 }
}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank_verdict.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("wrote results/ml/fisher_rank_verdict.json")
