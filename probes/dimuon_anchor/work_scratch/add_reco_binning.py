"""Make the closure bin the simulated events the way the data is binned.

The data are binned by their OBSERVED kinematics, which for data *are* the
reconstructed ones. Training (`fit_anchors_v2.sample_bins_v2`) bins simulated events
by RECONSTRUCTED kinematics, correctly. The closure did neither: it applied the
response to the truth of the observed events and then histogrammed the result in the
OBSERVED event's cell, so a simulated event that migrated across a bin boundary was
still counted in its parent cell.

That is a real inconsistency, and it biases the per-cell simulated width because the
response varies by 2.78x across the grid. Auditor B measured the consequence on the
same checkpoint: sigma_sim lower by a median -5.47%.

This adds `--reco-binning`, which keeps only the simulated events whose reconstructed
kinematics land in the cell being tested. The default stays off so existing artifacts
are not silently replaced; the comparison is then a measurement, not a claim.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py")
s = p.read_text(encoding="utf-8")

# --- 1. the flag
old_flag = '''    ap.add_argument("--out", default=None,
                    help="output directory (default results/ml); use a per-checkpoint "
                         "directory to keep every run instead of overwriting one file")'''
new_flag = '''    ap.add_argument("--out", default=None,
                    help="output directory (default results/ml); use a per-checkpoint "
                         "directory to keep every run instead of overwriting one file")
    ap.add_argument("--reco-binning", action="store_true",
                    help="bin simulated events by their RECONSTRUCTED kinematics, as "
                         "the data are. Off by default so existing artifacts are not "
                         "silently replaced.")'''
assert old_flag in s, "arg block not found"
s = s.replace(old_flag, new_flag, 1)

# --- 2. the selection
old_fill = '''                r = simulate_slice(sim, kin, idx, m0, args.n_resample, rng)
                hs = np.histogram(r["m"], bins=edges)[0].astype(np.float64)'''
new_fill = '''                r = simulate_slice(sim, kin, idx, m0, args.n_resample, rng)
                if args.reco_binning:
                    # keep only simulated events whose RECONSTRUCTED kinematics lie in
                    # this cell, which is how the data select
                    ab_r = 0.5 * (np.abs(r["eta1"]) + np.abs(r["eta2"]))
                    ap_r = 0.5 * (r["pt1"] + r["pt2"])
                    keep = ((ab_r >= ETA_EDGES[ie]) & (ab_r < ETA_EDGES[ie + 1])
                            & (ap_r >= PT_EDGES[ip]) & (ap_r < PT_EDGES[ip + 1]))
                    n_keep = int(keep.sum())
                    if n_keep < 500:
                        report.setdefault("gated_out", []).append(
                            {"region": region, "ieta": ie, "ipt": ip,
                             "sigma_data_MeV": fd["sigma"] * 1000,
                             "anchor_MeV": (a_sig or float("nan")) * 1000,
                             "reason": f"only {n_keep} simulated events stay in the cell"})
                        continue
                    r = dict(r)
                    r["m"] = r["m"][keep]
                hs = np.histogram(r["m"], bins=edges)[0].astype(np.float64)'''
assert old_fill in s, "fill block not found"
s = s.replace(old_fill, new_fill, 1)

# --- 3. record which binning was used
old_tol = '''              "tolerance": TOLERANCE, "primary_criteria": list(PRIMARY),'''
new_tol = '''              "tolerance": TOLERANCE, "primary_criteria": list(PRIMARY),
              "reco_binning": bool(args.reco_binning),'''
assert old_tol in s, "report block not found"
s = s.replace(old_tol, new_tol, 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("validate_hist.py: --reco-binning added (default off)")
