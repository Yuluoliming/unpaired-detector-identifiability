# -*- coding: utf-8 -*-
"""T4/E1 figures: delta m/m structure, data (filled) vs Z simulation (open).

One PNG per resonance x binning category, written to verify/T4/figs/:
  E1_<res>_a.png  mu+ phi 12 bins x signed-eta 4 bins
  E1_<res>_b.png  same for mu-
  E1_<res>_c.png  mu+ signed-eta 8 bins (J/psi split by tagged-muon pT)
  E1_<res>_d.png  same for mu-
Colour encodes charge (mu+ red, mu- blue); filled = data, open = simulation.
Only Z has a simulation sample in this step, so the J/psi and Upsilon(1S) figures
carry data only (stated in the panel note).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
V = os.path.join(HERE, "..", "verify", "T4")
FIG = os.path.join(V, "figs")
DATA = os.path.join(V, "E1_fit_data.json")
MC = os.path.join(V, "E1_fit_mc_z.json")
SHAPE = os.path.join(V, "E1_charge_phi_eta_structure.json")

COL = {"plus": "#C0392B", "minus": "#1F4E9C"}
LBL = {"plus": r"$\mu^+$", "minus": r"$\mu^-$"}
CAT_TITLE = {"a": r"$\mu^+$: 12 $\varphi$ bins x 4 signed-$\eta$ bins",
             "b": r"$\mu^-$: 12 $\varphi$ bins x 4 signed-$\eta$ bins",
             "c": r"$\mu^+$: 8 signed-$\eta$ bins",
             "d": r"$\mu^-$: 8 signed-$\eta$ bins"}


def bins_of(obj, res):
    b = obj["bins"]
    return b[res] if isinstance(b, dict) else b


def ref_of(obj, res):
    r = obj["reference"]
    return r[res] if isinstance(r, dict) and res in r else r


def series(obj, res, cat, role, pt_col=None):
    """Return dict eta_idx -> {x, y, err, label}."""
    out = {}
    for b in bins_of(obj, res):
        if b["category"] != cat or b["role"] != role:
            continue
        pc = b.get("pt_col")
        if pt_col is not None and pc != pt_col:
            continue
        if pt_col is None and cat in ("c", "d") and pc is not None:
            continue
        if not b.get("converged") or "dmm" not in b:
            continue
        e = b["eta_idx"]
        d = out.setdefault(e, {"x": [], "y": [], "err": [], "eta_lo": b["eta_lo"],
                               "eta_hi": b["eta_hi"]})
        if cat in ("a", "b"):
            d["x"].append(0.5 * (b["phi_lo"] + b["phi_hi"]))
        else:
            d["x"].append(0.5 * (b["eta_lo"] + b["eta_hi"]))
        d["y"].append(b["dmm"])
        d["err"].append(b["dmm_err"])
    for d in out.values():
        for k in ("x", "y", "err"):
            d[k] = np.asarray(d[k], dtype=np.float64)
    return out


def curve(json_shape, key, role, eta_idx):
    try:
        b = json_shape[key][role][str(eta_idx)]
    except KeyError:
        return None
    if not b.get("converged"):
        return None
    return b


def fig_ab(res, cat, role, data, mc, shape):
    s = series(data, res, cat, role)
    sm = series(mc, res, "a" if role == "plus" else "b", role) if res == "z" else {}
    sh = shape[res][role]
    shm = shape["z_mc"][role] if res == "z" else {}
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), sharey=True)
    for k, e in enumerate(sorted(s)):
        ax = axes[k]
        ax.axhline(0.0, color="0.75", lw=0.8, zorder=0)
        d = s[e]
        ax.errorbar(d["x"], d["y"], yerr=d["err"], fmt="o", ms=4.2, lw=0.9,
                    color=COL[role], capsize=1.6, label="data", zorder=3)
        phi = np.linspace(-np.pi, np.pi, 200)
        b = curve(shape, res, role, e)
        if b is not None:
            ax.plot(phi, b["a0"] + b["a1"] * np.cos(phi) + b["a2"] * np.sin(phi),
                    color=COL[role], lw=1.4, alpha=0.85, zorder=2)
        if res == "z" and e in sm:
            m = sm[e]
            ax.errorbar(m["x"], m["y"], yerr=m["err"], fmt="s", ms=4.6, mfc="none",
                        lw=1.0, color="0.25", capsize=1.6, label="simulation", zorder=4)
            bm = curve({"z_mc": shape["z_mc"]}, "z_mc", role, e)
            if bm is not None:
                ax.plot(phi, bm["a0"] + bm["a1"] * np.cos(phi) + bm["a2"] * np.sin(phi),
                        color="0.25", lw=1.2, ls="--", zorder=2)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        ax.set_title(r"$\eta\in[%.1f,%.1f)$" % (d["eta_lo"], d["eta_hi"]), fontsize=9)
        if k == 0:
            ax.set_ylabel(r"$\delta m/m$ (rel. to inclusive peak)")
        ax.set_xlabel(r"$\varphi$")
        txt = ""
        if b is not None:
            txt = r"$A=%.2e$" % b["A"] + "\n" + r"$\phi_0=%.2f$" % b["phase"]
            if res == "z" and bm is not None:
                txt += "\n" + r"$A_{sim}=%.2e$" % bm["A"]
        ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=7.5, va="bottom")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(fontsize=8, loc="upper left")
    note = ("data (filled) vs Z simulation (open); only Z has a simulation sample"
            if res == "z" else "data only: no simulation sample for this resonance in E1")
    fig.suptitle("%s (%s): %s -- %s" % (res, {"jpsi": r"$J/\psi$", "ups1s": r"$\Upsilon(1S)$",
                                              "z": r"$Z$"}[res],
                                        CAT_TITLE[cat], note), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def fig_cd(res, cat, role, data, mc, shape):
    s = series(data, res, cat, role)
    sm = series(mc, res, cat, role) if res == "z" else {}
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axhline(0.0, color="0.75", lw=0.8, zorder=0)
    mk = {"jpsi": [("o", "pT 3.5-8 GeV"), ("s", "pT 8-40 GeV")]}.get(res, [(None, None)])
    for pc, (m, lab) in enumerate(mk):
        s2 = series(data, res, cat, role, pt_col=(pc if res == "jpsi" else None))
        if not s2:
            continue
        e = sorted(s2)
        x = np.array([0.5 * (s2[k]["eta_lo"] + s2[k]["eta_hi"]) for k in e])
        y = np.array([s2[k]["y"][0] for k in e])
        er = np.array([s2[k]["err"][0] for k in e])
        ax.errorbar(x, y, yerr=er, fmt=m or "o", ms=5.0, color=COL[role], capsize=2.0,
                    lw=1.0, label=("data " + lab) if lab else ("data" if res != "z"
                                                              else "data (%s)" % LBL[role]))
    if res == "z" and sm:
        e = sorted(sm)
        x = np.array([0.5 * (sm[k]["eta_lo"] + sm[k]["eta_hi"]) for k in e])
        y = np.array([sm[k]["y"][0] for k in e])
        er = np.array([sm[k]["err"][0] for k in e])
        ax.errorbar(x, y, yerr=er, fmt="s", ms=5.2, mfc="none", color="0.25", capsize=2.0,
                    lw=1.0, label="simulation")
    ax.set_xlabel(r"signed $\eta$ of the tagged muon")
    ax.set_ylabel(r"$\delta m/m$ (rel. to inclusive peak)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    note = ("data (filled) vs Z simulation (open)" if res == "z"
            else "data only: no simulation sample for this resonance in E1")
    fig.suptitle("%s: %s -- %s" % (res, CAT_TITLE[cat], note), fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def main():
    data = json.load(open(DATA, encoding="utf-8"))
    mc = json.load(open(MC, encoding="utf-8"))
    shape = json.load(open(SHAPE, encoding="utf-8"))["shape_a_b"]
    os.makedirs(FIG, exist_ok=True)
    made = []
    for res in ("jpsi", "ups1s", "z"):
        for cat, role in (("a", "plus"), ("b", "minus"), ("c", "plus"), ("d", "minus")):
            fig = (fig_ab if cat in ("a", "b") else fig_cd)(res, cat, role, data, mc, shape)
            out = os.path.join(FIG, "E1_%s_%s.png" % (res, cat))
            fig.savefig(out, dpi=140)
            plt.close(fig)
            made.append(out)
            print("wrote", os.path.basename(out))
    print("%d figures in %s" % (len(made), os.path.abspath(FIG)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
