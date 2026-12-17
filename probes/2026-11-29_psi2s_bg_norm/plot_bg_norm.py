# -*- coding: utf-8 -*-
"""Figure: the psi(2S) template compared with its own selection (probes/2026-11-29_psi2s_bg_norm)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_psi2s_bg_norm")
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
LOW_I = (2, 7, 12, 17)
WIN = (3.5661, 3.8061)
LOW = (3.4461, 3.5661)
HIGH = (3.8061, 3.9261)
POLE = 3.68610
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    k = json.load(open(os.path.join(HERE, "bg_norm2.json")))
    p = json.load(open(os.path.join(HERE, "bg_profile.json")))
    m = np.array(p["mass"])
    fig, ax = plt.subplots(1, 3, figsize=(24.0, 7.6))
    # (a) the two template choices against the two bands
    a = ax[0]
    xs = np.arange(len(CELLS))
    r_all = [k[str(c)]["B_all"] / k[str(c)]["B_bands"] for c in CELLS]
    r_st = [k[str(c)]["ratio_st"] for c in CELLS]
    a.bar(xs - 0.19, r_all, width=0.36, color="#94A3B8", label="k fitted on all pairs (the chain)")
    a.bar(xs + 0.19, r_st, width=0.36, color="#3B82F6", label="k fitted above the muon steps")
    a.axhline(1.0, color="#1F2937", lw=1.2)
    a.axhspan(0.95, 1.05, color="#10B981", alpha=0.12)
    a.set_xticks(xs)
    a.set_xticklabels([("cell %d" % c) + ("\n(low pT)" if c in LOW_I else "") for c in CELLS], fontsize=11)
    for i, (u, v) in enumerate(zip(r_all, r_st)):
        a.text(xs[i] - 0.19, u + 0.02, "%.2f" % u, ha="center", fontsize=10, color="#334155")
        a.text(xs[i] + 0.19, v + 0.02, "%.2f" % v, ha="center", fontsize=10, color="#1D4ED8")
    a.set_ylabel("window background / two control bands", fontsize=13)
    a.set_title("(a) fitting k on the selection the template serves\ncloses the 32 to 50 per cent gap", fontsize=14)
    a.legend(fontsize=12, loc="lower left")
    a.set_ylim(0.0, 1.25)
    # (b) and (c) the OS/SS profile of the two extremes
    for panel, cell in ((1, 2), (2, 17)):
        q = ax[panel]
        d = p["cells"][str(cell)]
        os_st = np.array(d["os_st"]); ss_st = np.array(d["ss_st"])
        sel = (m >= 3.44) & (m < 3.95) & (ss_st > 0)
        ratio = os_st[sel] / np.maximum(ss_st[sel], 1)
        err = ratio / np.sqrt(np.maximum(ss_st[sel], 1))
        q.errorbar(m[sel], ratio, yerr=err, fmt="o", ms=3.2, lw=0.8, color="#334155", label="above the steps: OS/SS")
        q.axvspan(WIN[0], WIN[1], color="#F59E0B", alpha=0.10)
        q.axvspan(LOW[0], LOW[1], color="#94A3B8", alpha=0.12)
        q.axvspan(HIGH[0], HIGH[1], color="#94A3B8", alpha=0.12)
        x = m - POLE
        k0a, k1a = k[str(cell)]["k0_all"], k[str(cell)]["k1_all"]
        k0, k1 = k[str(cell)]["k0"], k[str(cell)]["k1"]
        q.plot(m[sel], k0a + k1a * x[sel], color="#94A3B8", lw=2.0, label="k on all pairs")
        q.plot(m[sel], k0 + k1 * x[sel], color="#3B82F6", lw=2.0, label="k above the steps")
        q.set_xlabel("reconstructed dimuon mass [GeV]", fontsize=13)
        q.set_ylabel("OS / SS above the steps", fontsize=13)
        q.set_title("(%s) cell %d: %s" % ("bc"[panel - 1], cell, "the peak dominates the window, the bands set k"), fontsize=14)
        q.legend(fontsize=11)
        q.grid(alpha=0.25)
    fig.suptitle("The psi(2S) template fitted on all pairs undershoots the selection it is applied to", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(OUT, "template_selection.png")
    fig.savefig(path, dpi=110)
    print("wrote", path)
if __name__ == "__main__":
    main()