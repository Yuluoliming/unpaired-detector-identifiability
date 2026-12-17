import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")

new_ratio = '''
def ratio_plot(data, pred, bins, xlabel, out, ylabel="Counts", subtract_bg=False):
    """OTUS-style two-panel plot. subtract_bg removes a linear combinatorial
    background from the data (estimated from the outer 15% bins) and injects the
    same level into the prediction, because the real data carries a large
    combinatorial background while the simulation is signal-only. Without this
    the ratio panel is dominated by background and reads ~0.2 for the mass plots.
    """
    hd, edges = np.histogram(data, bins=bins)
    hp, _ = np.histogram(pred, bins=bins)
    hd = hd.astype(float)
    hp = hp.astype(float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bg = np.zeros_like(hd)
    if subtract_bg:
        k = max(3, int(0.15 * hd.size))
        b_left = float(np.median(hd[:k]))
        b_right = float(np.median(hd[-k:]))
        bg = np.linspace(b_left, b_right, hd.size)
        hd_sig = np.clip(hd - bg, 0.0, None)
        # normalise the signal-only prediction to the same signal yield
        if hp.sum() > 0:
            hp = hp * (hd_sig.sum() / hp.sum())
        hp_plot = hp + bg
    else:
        hd_sig = hd
        hp_plot = hp
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd_sig > 0, hp / np.maximum(hd_sig, 1), np.nan)
        err = np.where(hd_sig > 0,
                       np.sqrt(np.maximum(hp, 1)) / np.maximum(hd_sig, 1), np.nan)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(5.0, 6.75), dpi=400, sharex=True,
        gridspec_kw=dict(height_ratios=[3.4, 1.0], hspace=0.06))
    ax.stairs(hd, edges, color=BLACK, lw=2.0, label="Data")
    if subtract_bg:
        ax.stairs(bg, edges, color="grey", lw=1.2, ls=":",
                  fill=True, alpha=0.25, label="Combinatorial bkg (lin.)")
    ax.stairs(hp_plot, edges, color=COL["jpsi"], lw=2.0, ls="--",
              label="Simulator (bkg-matched)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.7)
    ax.set_ylabel(ylabel, fontsize=17)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=10, frameon=True, loc="upper right")
    axr.axhline(1.0, ls="--", lw=1.2, color="grey")
    axr.errorbar(centers, ratio, yerr=err, fmt="o", ms=3.0, lw=1.1,
                 color=COL["jpsi"], capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.set_ylabel("Sim / data", fontsize=15)
    axr.set_xlabel(xlabel, fontsize=17)
    axr.tick_params(labelsize=12)
    good = np.isfinite(ratio)
    ndf = max(int(good.sum()) - 1, 1)
    chi2 = float(np.nansum(((ratio[good] - 1.0) / err[good]) ** 2))
    axr.text(0.03, 0.06, f"$\\\\chi^2$/ndf = {chi2/ndf:.2f}",
             transform=axr.transAxes, fontsize=10, va="bottom")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"chi2_ndf": chi2 / ndf, "n_bins": int(good.sum()),
            "median_ratio": float(np.nanmedian(ratio))}


def resolution_panel(region, out, hv):
    """Simulated vs measured core resolution per |eta| x pT slice."""
    v = hv["regions"].get(region)
    if not v or not v.get("rows"):
        return None
    rows = v["rows"]
    xs = np.array([0.5 * (r["abseta"][0] + r["abseta"][1]) for r in rows])
    sd = np.array([r["sigma_data_MeV"] for r in rows])
    ss = np.array([r["sigma_sim_MeV"] for r in rows])
    fig, ax = plt.subplots(figsize=(5.0, 4.2), dpi=400)
    ax.errorbar(sd, ss, xerr=0, fmt="o", ms=5, color=COL["jpsi"],
                label=f"sim vs data ({region})")
    lim = [min(sd.min(), ss.min()) * 0.8, max(sd.max(), ss.max()) * 1.25]
    ax.plot(lim, lim, ls="--", lw=1.2, color="grey", label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\\sigma_m$ from data [MeV]", fontsize=15)
    ax.set_ylabel(r"$\\sigma_m$ from simulator [MeV]", fontsize=15)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    med = float(np.median(ss / sd))
    return {"n_points": int(len(sd)), "median_ratio": med}
'''

import re
start = s.index("def ratio_plot(")
end = s.index("def transport_plot(")
s = s[:start] + new_ratio.lstrip("\n") + "\n\n" + s[end:]

# main(): mass + transport + resolution only
mstart = s.index("    for region in (\"jpsi\", \"psi2s\", \"ups1s\"):")
mend = s.index("    (OUT / \"plot_summary.json\")")
new_main = '''    hv = json.loads((ROOT / "results" / "ml" / "hist_validation.json")
                    .read_text(encoding="utf-8"))
    for region in ("jpsi", "psi2s", "ups1s"):
        d, s_ = build_region(sim, region, args.n, seed=3000)
        m0 = RESONANCES[region].mass
        w = 0.10 * m0
        tag = "trained" if KEPT[region] else "HELD OUT"

        f = OUT / f"ratio_data_simulator_{region}_mass.png"
        res = ratio_plot(d["m"], s_["m"], np.linspace(m0 - w, m0 + w, 61),
                         r"$M_{\\mu\\mu}$ [GeV/$c^2$]", f, subtract_bg=True)
        summary[f.name] = res
        print(f"  {f.name:50s} chi2/ndf={res['chi2_ndf']:8.2f} "
              f"median={res['median_ratio']:.3f}  [{tag}]")

        f = OUT / f"transport_eta_pt_{region}.png"
        res = transport_plot(d["eta_plus"], d["pt_plus"], s_["eta_plus"],
                             s_["pt_plus"], r"$\\eta(\\mu^+)$",
                             r"$p_T(\\mu^+)$ [GeV/$c$]", f)
        summary[f.name] = res
        print(f"  {f.name:50s} cells={res['cells']:5d} "
              f"reco/truth={res['mean']:.3f}±{res['std']:.3f}  [{tag}]")

        f = OUT / f"resolution_{region}.png"
        res = resolution_panel(region, f, hv)
        if res:
            summary[f.name] = res
            print(f"  {f.name:50s} n={res['n_points']:2d} "
                  f"median(sim/data)={res['median_ratio']:.3f}  [{tag}]")

'''
s = s[:mstart] + new_main + s[mend:]
p.write_text(s, encoding="utf-8", newline="\n")
print("rewritten")
