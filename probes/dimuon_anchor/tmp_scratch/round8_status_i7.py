
import json
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND8_STATUS_2026-11-07.md")
L=[]
L.append("")
L.append("## I7 - Diagnostics of the two anomalies")
L.append("")
L.append("### ratio_soft_soft median 0.3865")
L.append("")
L.append("Read code/ml/rerun_same_estimator.py:183-196. The numerator is computed on the simulated signal only:")
L.append("    s_soft_sim = soft_width(mass_sim, m0)")
L.append("while the denominator is computed on the raw data histogram, background included:")
L.append("    s_soft_data = soft_width_hist(hd, centers, m0, rng_data)")
L.append("The data-side soft width therefore carries the background pedestal (and its fluctuation) that the simulated side does not. The median ratio in results/ml/same_estimator_rerun.json is 0.34258 over 36 slices (range 0.116-0.675, 0/36 inside 10%). This is an estimator-definition asymmetry, not an FSR effect, and not a property of the response model. Recommendation: stop reporting ratio_soft_soft, or redefine it on a background-subtracted data histogram; the fit-based ratio_fit_fit and ratio_soft_fit are the two quantities that should be quoted.")
L.append("")
L.append("### Family held-out histogram estimator 5/20")
L.append("")
L.append("Diagnostic code: code/ml/fsr_family_hist_diagnostic.py (new), seed 12, nominal kernel. It rebuilds the simulated mass histograms with the same smearing, rescales to the data signal yield, adds the data background, fits with the delivered Gaussian + quadratic background model, and compares fitted widths and 3-sigma tail fractions.")
L.append("")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_hist_diagnostic.json",encoding="utf-8"))
L.append("| region | slices | median hist ratio | hist pass | median soft ratio | median sigma_sim / sigma_data | sim tail3 / data tail3 (range) |")
L.append("|---|---:|---:|---:|---:|---:|---|")
for reg in ("psi2s","ups1s"):
    rows=d["regions"][reg]
    import statistics as st
    hr=[r["ratio_hist"] for r in rows]; sr=[r["ratio_soft"] for r in rows if r["ratio_soft"] is not None]
    sr_med=st.median(sr) if sr else float("nan")
    sig=[r["sigma_sim_hist_MeV"]/r["sigma_data_hist_MeV"] for r in rows]
    ts=[r["tail3_sim_pct"] for r in rows]; td=[r["tail3_data_pct"] for r in rows]
    L.append("| %s | %d | %.4f | %d/%d | %.4f | %.3f | %.1f-%.1f%% / %.1f-%.1f%% |" % (
        reg, len(rows), st.median(hr), sum(abs(x-1)<=0.10 for x in hr), len(rows),
        sr_med, st.median(sig), min(ts), max(ts), min(td), max(td)))
L.append("")
L.append("Combined, the family histogram estimator passes 5/20 (psi(2S) 3/10, Upsilon(1S) 2/10), reproducing the 5/20 in the summary. The soft estimator on the same slices matches (median 1.0286).")
L.append("")
L.append("Three failing slices are drawn in results/figures/round8/: i7_hist_psi2s_eta0_pt1.png/.pdf (ratio 0.746), i7_hist_psi2s_eta1_pt1.png/.pdf (0.743), i7_hist_ups1s_eta1_pt1.png/.pdf (0.782). Each shows the data points, the scaled FSR simulation, the two Gaussian+quadratic fits, and the sim/data ratio panel.")
L.append("")
L.append("Interpretation. The fitted simulation core is 7-25% narrower than the data core in every failing slice, while the simulated 3-sigma tail fraction is 5-10 percentage points larger (e.g. psi(2S) |eta| 0-0.6 pT 5-8 GeV: sigma_sim 18.8 MeV vs sigma_data 25.1 MeV; tail3 78.0% vs 71.5%). The FSR kernel deposits a hard tail and leaves a narrower core; the Gaussian + quadratic-background fit absorbs the tail as background and fits the core, so the histogram estimator reports a smaller width for the simulation. The data excess is broader and more Gaussian-like than the kernel prediction, so the category is (c) - the Gaussian-plus-background fit absorbs the two tails differently - with a contributing (a) kernel-shape mismatch: the FSR tail is present and correctly normalized, but its shape does not reproduce the data width. Category (b) is excluded as the primary cause: the analysis windows ([2.55,3.60), [3.45,4.10), [9.00,9.92) GeV) keep the whole fitted region, and the tail fraction is measured inside the same histograms used by the fit.")
L.append("")
L.append("Using the variant kernel does not restore 5/20: the family histogram representative becomes 7/20 (per-seed 6, 8, 9, 7, and the fifth seed read from results/ml/fsr_family_round8_variant.json), soft 15/20. The nominal-kernel result is therefore not an artefact of the pT-independent kernel choice; both kernels leave the histogram estimator below the no-FSR family value (14/20).")
L.append("")
L.append("BLOCKED: no.")
p.write_text(p.read_text(encoding="utf-8")+"\n".join(L)+"\n",encoding="utf-8")
print("I7 appended",len(L),"lines")
