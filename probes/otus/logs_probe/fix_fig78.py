from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")

# fig7: shorter title, no padding bug
t = t.replace(
 '    axis.set_title("A1: frozen shape + ONE scale is held at the declared calibration by a "\n                   "1-parameter anchor (no pairs)")',
 '    axis.set_title("A1: frozen shape + ONE scale, held by a 1-parameter anchor (no pairs)",\n                   fontsize=10, pad=10)')
t = t.replace(
 '    fig.suptitle("Known-K bench, structured-scale probe (artifact-measured, Delphes not CMS)",\n                 fontsize=10)',
 '    fig.suptitle("Known-K bench, structured-scale probe (artifact-measured; Delphes, not CMS)",\n                 fontsize=9)')

# fig8: replace the spectra panel body with CDF panels
start = t.index("        axis.stairs(truth_hist, edges, label=\"truth prior\", color=\"#4c72b0\")")
end = t.index("    fig.suptitle(\"C1: CMS-marginal distribution-level unfolding")
new_body = '''        cdf_truth = np.cumsum(truth_hist) / max(truth_hist.sum(), 1.0)
        cdf_data = np.cumsum(data_hist) / max(data_hist.sum(), 1.0)
        cdf_unfolded = np.cumsum(unfolded) / max(unfolded.sum(), 1.0)
        axis.step(centres, cdf_truth, where="mid", label="truth prior", color="#4c72b0", lw=1.8)
        axis.step(centres, cdf_data, where="mid", label="CMS data (identity)", color="#999999", lw=1.4)
        axis.step(centres, cdf_unfolded, where="mid", label="Richardson-Lucy unfolded",
                  color="#c44e52", lw=1.6)
        axis.set_xlabel("dimuon mass [GeV]")
        axis.set_ylabel("cumulative fraction")
        axis.legend(fontsize=7, loc="lower right")
        axis.set_title(
            f"{PRETTY[sample]}: W1 {block['identity_w1'] * 1e3:.1f} -> "
            f"{block['unfolded_w1'] * 1e3:.1f} MeV "
            f"({100 * block['unfolded_over_identity']:.1f}% of identity)"
        )
'''
t = t[:start] + new_body + t[end:]
p.write_text(t, encoding="utf-8")
print("fig7/fig8 fixed")
