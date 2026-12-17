"""W4: same-sign dimuon pairs as an independent background template.

Builds the same-sign J/psi histogram on the anchor mass grid (0.5 MeV bins),
normalised in the sidebands |m-M0| > 60 MeV and subtracted from the
opposite-sign histogram.  Scans the sideband start (40,60,80,100 MeV) and the
window (+-150,+-250 MeV).  Also stores the 12 training-cell templates for W5.

The same-sign sample is work/datasets/dimuon_pairs_ss_v1 (14 shards,
54,051,396 pairs, selection documented in its manifest.json).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

SS_DIR = C.ROOT / "work" / "datasets" / "dimuon_pairs_ss_v1"


def build_ss(edges):
    nb = len(edges) - 1
    ss = np.zeros((nb, 12), dtype=np.int64)
    lo, hi = edges[0], edges[-1]
    total = 0
    for sh in sorted(SS_DIR.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"].astype(np.float64)
            sel = (m >= lo) & (m < hi)
            if not sel.any():
                continue
            mm = m[sel]
            e1 = z["eta1"][sel].astype(np.float64)
            e2 = z["eta2"][sel].astype(np.float64)
            p1 = z["pt1"][sel].astype(np.float64)
            p2 = z["pt2"][sel].astype(np.float64)
        im = np.searchsorted(edges, mm, side="right") - 1
        abseta = 0.5 * (np.abs(e1) + np.abs(e2))
        apt = 0.5 * (p1 + p2)
        ie = np.clip(np.searchsorted(C.ETA_EDGES, abseta, side="right") - 1, 0, 3)
        ip = np.clip(np.searchsorted(C.PT_EDGES, apt, side="right") - 1, 0, 4)
        keep = (im >= 0) & (im < nb)
        cell = np.full(im.shape, -1, dtype=np.int64)
        for k, (a, b) in enumerate(C.TRAIN_CELLS):
            cell[(ie == a) & (ip == b)] = k
        kk = keep & (cell >= 0)
        np.add.at(ss, (im[kk], cell[kk]), 1)
        total += int(kk.sum())
        print(sh.name, "selected", int(sel.sum()), "in 12 cells", int(kk.sum()))
    return ss, total


def rebin2(h):
    n = (len(h) // 2) * 2
    return h[:n].reshape(-1, 2).sum(axis=1), n


def main():
    h, edges, c = C.load_anchor()
    windows = [0.15, 0.25]
    # common grid: anchor bins inside +-250 MeV
    sel = (c >= C.M0 - 0.25) & (c <= C.M0 + 0.25)
    idx = np.flatnonzero(sel)
    e = np.concatenate([[edges[idx[0]]], edges[idx + 1]])
    cc = 0.5 * (e[:-1] + e[1:])
    print("grid", e[0], e[-1], len(cc))
    ss, total = build_ss(e)
    os_all = h[:, :, :].sum(axis=(1, 2)).astype(np.float64)
    os_cells = np.stack([C.cell_hist(h, a, b) for a, b in C.TRAIN_CELLS], axis=1)
    os_win = os_all[idx]
    os_cells_win = os_cells[idx, :]
    rep = {"m0_GeV": C.M0, "n_ss_in_12_cells": int(total),
           "grid_GeV": [float(e[0]), float(e[-1])], "bin_MeV": 0.5,
           "windows": {}}
    for win in windows:
        inwin = np.abs(cc - C.M0) <= win
        for start in (0.04, 0.06, 0.08, 0.10):
            side = np.abs(cc - C.M0) > start
            side &= inwin
            os_side = float(os_win[side].sum())
            ss_side = float(ss[side, :].sum())
            scale = os_side / ss_side if ss_side > 0 else float("nan")
            ss_sub = ss.sum(axis=1) * scale
            sub = os_win - ss_sub
            key = f"win{int(win*1000)}_sb{int(start*1000)}"
            rep["windows"][key] = {
                "window_half_GeV": win, "sideband_start_GeV": start,
                "os_side": os_side, "ss_side": ss_side, "scale": scale,
                "ss_over_os_side": ss_side / os_side if os_side else None,
                "raw_os_fwhm_MeV": C.fwhm(os_win[inwin], cc[inwin]) * 1000,
                "ss_sub_fwhm_MeV": C.fwhm(sub[inwin], cc[inwin]) * 1000,
                "n_negative_bins_in_window": int((sub[inwin] < 0).sum()),
                "n_bins_in_window": int(inwin.sum()),
            }
            print(key, rep["windows"][key]["raw_os_fwhm_MeV"],
                  rep["windows"][key]["ss_sub_fwhm_MeV"],
                  "scale", scale)
    # 1 MeV variant for the main configuration (+-150, 60)
    idx150 = np.flatnonzero(np.abs(cc - C.M0) <= 0.15)
    ee = e[idx150[0]:idx150[-1] + 2]
    # sum pairs of 0.5 MeV bins from the lowest edge of the 150 MeV window
    n0 = idx150[0]
    m1 = (idx150[-1] + 1 - n0) // 2 * 2
    c1 = 0.5 * (e[n0:n0 + m1:2] + e[n0 + 2:n0 + m1 + 2:2]) if False else None
    # use bin edges directly: pair edges
    edges1 = e[n0:n0 + m1 + 1:2]
    centers1 = 0.5 * (edges1[:-1] + edges1[1:])
    os1 = os_win[n0:n0 + m1].reshape(-1, 2).sum(axis=1)
    ss1 = ss[n0:n0 + m1, :].sum(axis=1).reshape(-1, 2).sum(axis=1)
    side1 = np.abs(centers1 - C.M0) > C.SB_START
    scale1 = os1[side1].sum() / ss1[side1].sum()
    sub1 = os1 - scale1 * ss1
    rep["one_MeV_check"] = {
        "raw_os_fwhm_MeV": C.fwhm(os1, centers1) * 1000,
        "ss_sub_fwhm_MeV": C.fwhm(sub1, centers1) * 1000,
        "scale": float(scale1), "n_bins": int(len(centers1)),
        "os_side": float(os1[side1].sum()), "ss_side": float(ss1[side1].sum()),
    }
    print("1 MeV check", rep["one_MeV_check"])
    # Same-sign shape against the 260,068-event single-shard OS sample used by
    # estimator B (fwhm_systematics.py, cap=200,000).
    m_single = C.load_single_shard_window(C.M0 - 0.25, C.M0 + 0.25)
    os_single = np.histogram(m_single, bins=e)[0].astype(np.float64)
    rep["single_shard_os"] = {"n_data": int(m_single.size), "windows": {}}
    for win in windows:
        inwin = np.abs(cc - C.M0) <= win
        side = (np.abs(cc - C.M0) > C.SB_START) & inwin
        scale = os_single[side].sum() / ss[side, :].sum()
        sub = os_single - scale * ss.sum(axis=1)
        rep["single_shard_os"]["windows"][f"win{int(win*1000)}_sb60"] = {
            "raw_os_fwhm_MeV": C.fwhm(os_single[inwin], cc[inwin]) * 1000,
            "ss_sub_fwhm_MeV": C.fwhm(sub[inwin], cc[inwin]) * 1000,
            "scale": float(scale),
            "os_side": float(os_single[side].sum()),
            "ss_side": float(ss[side, :].sum()),
            "n_negative_bins_in_window": int((sub[inwin] < 0).sum()),
        }
        print("single", win, rep["single_shard_os"]["windows"][f"win{int(win*1000)}_sb60"])
    C.OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.OUT / "w4_samesign_template.npz",
                        edges=e, centers=cc, ss_cells=ss, os_cells=os_cells_win,
                        os_total=os_win, ss_total=ss.sum(axis=1))
    C.write_json("w4_samesign_template.json", rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
