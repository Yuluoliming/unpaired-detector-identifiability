import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_paper_figs.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
"""from ml.paper_plots_helpers import (ANCHOR_FIT_WINDOW,  # noqa: E402
                                    build_region, fit_data_background, HISTS)""",
"""from ml.paper_plots import (ANCHOR_FIT_WINDOW, HISTS,  # noqa: E402
                            build_region, fit_data_background)""")
s = s.replace(
"""        sim_samples = s["m"][np.random.default_rng(7).choice(
            s["m"].size, min(int(s["m"].size * scale), s["m"].size * 4),
            replace=True)] if scale > 1 else s["m"]""",
"""        n_target = int(round(s["m"].size * scale))
        sim_samples = rng.choice(s["m"], max(n_target, 1),
                                 replace=n_target > s["m"].size)""")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched imports and sample scaling")
