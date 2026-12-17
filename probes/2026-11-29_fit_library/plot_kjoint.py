import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
PRIOR = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003,
                  0.002, 0.15, 0.008, 0.008, 0.02, 0.003])


def main():
    J = json.load(open(os.path.join(HERE, "kjoint.json")))
    names = [n.replace("_", " ") for n in J["names"]]
    share = np.array(J["share_J"], float)
    sz = np.array(J["sigma_Zonly"], float)
    sj = np.array(J["sigma_Jonly"], float)
    s0 = np.array(J["sigma_theta"], float)
    thj = np.array(J["theta_joint"], float)
    thz = np.array(J["theta_Z"], float)
    thJ = np.array(J["theta_J"], float)
    dz = (thj - thz) / sz
    dJ = (thj - thJ) / sj
    x = np.arange(len(names))

    fig, ax = plt.subplots(1, 3, figsize=(17.0, 5.8))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.20, top=0.80, wspace=0.26)

    ax[0].bar(x, share, width=0.66,
              color=[("#2c7fb8" if s >= 0.5 else "#bdbdbd") for s in share])
    ax[0].axhline(0.5, color="#c0392b", ls="--", lw=1.4)
    for i, s in enumerate(share):
        ax[0].text(i, s + 0.02, "%.2f" % s, ha="center", fontsize=8)
    ax[0].set_ylim(0, 1.30)
    ax[0].text(0.99, 0.985, "dashed line: the frozen 6.7 threshold, share = 0.5",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=8.5,
               color="#c0392b")
    ax[0].set_ylabel("information supplied by J/psi")
    ax[0].set_title("(a) ten of twelve are J/psi dominated")

    w = 0.26
    ax[1].bar(x - w, sz / PRIOR, width=w, color="#95a5a6", label="Z only")
    ax[1].bar(x, sj / PRIOR, width=w, color="#e59866", label="J/psi only")
    ax[1].bar(x + w, s0 / PRIOR, width=w, color="#2c7fb8", label="joint")
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.03, 3.2)
    ax[1].axhline(0.316, color="#7f8c8d", ls=":", lw=1.2)
    ax[1].axhline(0.949, color="#7f8c8d", ls=":", lw=1.2)
    ax[1].set_ylabel("sigma / prior width")
    ax[1].set_title("(b) the joint errors sit below both (dotted: the 0.316 and 0.949 tiers)",
                    fontsize=10)
    ax[1].legend(fontsize=9, ncol=3, loc="upper center", frameon=False)

    ax[2].bar(x - 0.19, dz, width=0.36, color="#8e44ad", label="against the Z-only fit")
    ax[2].bar(x + 0.19, dJ, width=0.36, color="#d35400", label="against the J/psi-only fit")
    ax[2].axhline(0.0, color="k", lw=0.8)
    for v in (-1.0, 1.0):
        ax[2].axhline(v, color="#bdc3c7", ls=":", lw=0.9)
    ax[2].set_ylim(-1.75, 1.75)
    ax[2].set_ylabel("joint minus single, in that fit's error")
    ax[2].set_title("(c) the joint fit sits closer to the Z-only solution", fontsize=10)
    ax[2].legend(fontsize=9, loc="upper right")

    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        a.grid(True, axis="y", alpha=0.3)
        a.set_axisbelow(True)

    fig.suptitle("One set of twelve parameters for both resonances, and the injection list it implies",
                 fontsize=14)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "joint_information.png")
    fig.savefig(path, dpi=150)
    print("wrote " + path)


if __name__ == "__main__":
    main()