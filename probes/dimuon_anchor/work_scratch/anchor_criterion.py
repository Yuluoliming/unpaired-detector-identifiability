import json, pathlib
# PDG natural widths (GeV) and our own measured Gaussian-equivalent resolution
PDG_GAMMA = {"jpsi": 92.6e-6, "psi2s": 294e-6, "ups1s": 54.0e-6,
             "ups2s": 32.0e-6, "z": 2.4952}
anc = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
print(f"{'resonance':10s} {'Gamma [MeV]':>12s} {'sigma_meas [MeV]':>17s} "
      f"{'Gamma/sigma':>12s} {'Gamma/m':>10s} {'anchor?':>10s}")
rows = {}
for r in ("jpsi", "psi2s", "ups1s", "ups2s", "z"):
    f = anc["regions"][r]["inclusive"].get("fit")
    if not f:
        continue
    sig = f["sigma"] * 1000.0
    m0 = f["mu"]
    g = PDG_GAMMA[r] * 1000.0
    ratio = g / sig
    ok = ratio < 0.1
    rows[r] = {"gamma_MeV": g, "sigma_MeV": sig, "gamma_over_sigma": ratio,
               "gamma_over_m": g / (m0 * 1000.0), "usable_as_anchor": ok}
    print(f"{r:10s} {g:12.1f} {sig:17.1f} {ratio:12.3f} "
          f"{g/(m0*1000):10.2e} {'YES' if ok else 'NO':>10s}")
out = {
  "criterion": ("A resonance can anchor the resolution at given kinematics only if "
                "(i) its muons populate that cell, and (ii) its natural width is much "
                "SMALLER than the detector resolution -- otherwise the observed width "
                "is dominated by the intrinsic line shape and the deconvolution is "
                "degenerate."),
  "measured": rows,
  "threshold_used": 0.1,
  "verdict": ("The three quarkonia have Gamma/sigma = 0.0006-0.008, two orders of "
              "magnitude below 1, so their observed width IS the detector resolution. "
              "The Z has Gamma/sigma = 3.09, i.e. its intrinsic width is three times "
              "the resolution it is supposed to measure, so it cannot anchor the "
              "resolution -- no matter how good the statistics are."),
  "why_no_information_above_40_GeV": [
    "no narrow resonance exists between Upsilon(2S) (10.02 GeV) and the Z (91.19 GeV) "
    "in this spectrum",
    "the Z is the only resonance whose muons reach 40-200 GeV, and Gamma/sigma = 3.09 "
    "makes its width useless as a resolution anchor",
    "its shape is additionally background dominated (S/B = 0.03, fracs[1] = 0.23-0.33) "
    "and its peak carries a 0.42% QED-FSR shift"
  ],
  "thesis": ("The constraint set of resonance anchors is bounded in muon pT (measured: "
             "3.5-40 GeV) and the boundary is set by a physical criterion -- natural "
             "width versus resolution -- not by statistics or effort.")
}
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_criterion.json")
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nwrote", p)
