"""Plot the 2a diagnostic: freeing {a, c, d} per resonance (kclass.py)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "class_split.png")

d = json.load(open(os.path.join(HERE, "kclass.json")))
a = json.load(open(os.path.join(HERE, "kclass_all.json")))
names = d["names"]
free = d["free"]
move = np.array(d["move_over_sigma"])
floor = np.array(d["move_noise_floor"])
dz = np.array(d["diff_over_sigma"])


def short(n):
    return n.replace("kappa", "k").replace("eps", "e")


lab = [short(n) for n in names]
x = np.arange(len(names))

fig = plt.figure(figsize=(16.5, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 1.7, 1.5], wspace=0.26,
                      left=0.055, right=0.985, top=0.80, bottom=0.19)

ax = fig.add_subplot(gs[0, 0])
ax.bar(x, move, width=0.62, color="#3B82F6", label="the move of each parameter")
ax.vlines(x, 0, floor, color="#6B7280", lw=2.0, ls=(0, (3, 1.5)),
          label="the noise floor of the freed freedom")
ax.axhline(0.3, color="#DC2626", lw=1.4, ls="--",
           label="design 2a's row threshold (0.30)")
for i in (0, 2):
    ax.text(i, move[i] + 0.06, "%.2f" % move[i], ha="center", fontsize=9.5, color="#1F2937")
ax.set_xticks(x)
ax.set_xticklabels(lab, rotation=38, ha="right", fontsize=10)
ax.set_ylabel("move, in units of the shared fit's sigma", fontsize=10.5)
ax.set_title("(a) freeing a, c and d per resonance moves the twelve:\n"
             "as much as the freedom's own noise, not more", fontsize=11)
ax.set_ylim(0, max(move.max(), floor.max()) * 1.18)
ax.legend(fontsize=9, loc="upper left", framealpha=0.95)

ax = fig.add_subplot(gs[0, 1])
xf = np.arange(len(free))
ax.axhline(0, color="#374151", lw=1.0)
ax.axhspan(-1, 1, color="#F3F4F6", zorder=0)
ax.vlines(xf, -1, 1, color="#9CA3AF", lw=1.2, ls=(0, (2, 2)))
vals = [dz[names.index(n)] for n in free]
ax.plot(xf, vals, "o", color="#8B5CF6", ms=9, zorder=3)
ax.axhline(1, color="#6B7280", lw=1.0, ls=":")
ax.axhline(-1, color="#6B7280", lw=1.0, ls=":")
for xi, v in zip(xf, vals):
    ax.text(xi, v + (0.16 if v >= 0 else -0.24), "%.2f" % v, ha="center", fontsize=9.5)
ax.set_xticks(xf)
ax.set_xticklabels([short(n) for n in free], rotation=38, ha="right", fontsize=10)
ax.set_ylabel("Z minus J/psi, in sigma of the difference", fontsize=10.5)
ax.set_ylim(-1.35, 1.35)
ax.set_title("(b) the six freed parameters:\nthe largest class difference is 0.84 sigma", fontsize=11)

ax = fig.add_subplot(gs[0, 2])
vals = [d["chi2_shared"], d["chi2_fixedmetric"], a["chi2_fixedmetric"]]
labels = ["shared\n(12 tied)", "a, c, d\nfreed (6)", "all twelve\nfreed (12)"]
yv = np.arange(3)[::-1]
ax.hlines(yv, min(vals) - 0.4, vals, color="#CBD5E1", lw=2.0)
ax.plot(vals, yv, "o", color="#0F766E", ms=10)
for yi, v, dchi, nd in zip(yv, vals, [None, d["delta_chi2_fixedmetric"], a["delta_chi2_fixedmetric"]],
                           [None, 6, 12]):
    ax.text(v + 0.12, yi, "%.2f" % v, va="center", fontsize=10)
    if dchi is not None:
        ax.text(v, yi - 0.30, "delta %.2f for %d, p %.2f" % (dchi, nd, 0.56 if nd == 6 else 0.91),
                fontsize=9, color="#334155", ha="center")
ax.set_yticks(yv)
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlim(min(vals) - 0.6, max(vals) + 1.4)
ax.set_xlabel("chi2 at the shared whitening", fontsize=10.5)
ax.set_title("(c) unsharing the response is free:\nchi2 4.9 for six parameters", fontsize=11)
ax.set_ylim(-0.6, 2.6)

fig.suptitle("Freeing a, c and d per resonance buys chi2 4.9 for six parameters (p 0.56) and moves the twelve by up to 1.9 sigma",
             fontsize=12.5, y=0.955)
fig.text(0.5, 0.035, "the moves are at the noise floor of the freedom itself (dashed grey): the data do not prefer separate responses",
         ha="center", fontsize=10, color="#4B5563")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
print("move max %.3f (%s)" % (move.max(), names[int(np.argmax(move))]))
print("diff max %.3f (%s)" % (np.max(np.abs(dz)), free[int(np.argmax(np.abs([dz[names.index(n)] for n in free])))]))
print("ratio max %.3f" % float(np.max([d["move_over_noise"][names.index(n)] for n in names])))
