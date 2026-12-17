# -*- coding: utf-8 -*-
"""Dump of the kit for the independent second implementation TMREV1 (probe; GPU needed for the full run).

Label: probe; written 2026-12-09 for the coordinator.  Nothing of the project is modified: the existing code
(probes/2026-12-09_global_track_rule/interp/gi_model.py and what it imports) is imported and called.

What it writes, per line (psi2S, Y1S, Y2S, Y3S):
  INPUTS (what the implementer sees)   <root>/inputs/<line>/tables.npz        small tables (fields, lever-arm map, grid, edges, pass table)
                                       <root>/inputs/<line>/part_BBB_CCC.npz  per-pair arrays of one kernel chunk (<= 1,000,000 pairs)
                                       <root>/inputs/<line>/manifest.json
  REFERENCE (never shown)              <ref>/reference/<line>.npz             histograms N, Nnp, B   [2, nrow, 14, nbins]
                                       <ref>/reference/<line>_info.json
  smoke: the same under <root>/smoke/inputs/ and <ref>/smoke/reference/ (first --smoke-chunks chunks of the first block
  only; they are the SAME chunks as the first chunks of a full run: same pool rows, same seeds, same chunk size).

Reference histograms are computed in the same run, by the project's own functions (NI.prep, NI.kin, NI.mass, NM.rows_of,
GI.ups_table / GI.charm_table, GG.make_model, HM.blocks) on exactly the chunks that are dumped.  The only code written
here is the histogram fill, because the original is nested inside gi_model.main() and cannot be imported; it is the same
six lines (checked in the full run against the stored gi_<line>_p1.npz, known answer: zero or rounding).

Variants of the reference
  N     fields (gt_fields.npz, key main_n2p0) + direction term "all" + pass weight        (gi_model's N; psi2S: its N)
  Nnp   the same, never weighted by the pass table                                        (gi_model's Nnp; psi2S: its N_nopass)
  B     the bare kernel: its own map OFF, no correction, no direction term, weight w only (ni_model's variant "B":
        NI.kin(pre, None, "off")).  Not in the stored gi_*_p1.npz files; the reference for it is made here.

Usage (one command per line is spawned by itself; run from anywhere):
  python -B dump_kit.py --smoke                     # first chunks of every line
  python -B dump_kit.py                             # full (about 9 M pairs per line; GPU)
  python -B dump_kit.py --lines Y1S                 # one line
  python -B dump_kit.py --device cpu --piece 5000 --smoke-chunks 2 --lines Y1S --root <tmp> --ref-root <tmp2>   # wiring test without GPU
Environment: set PYTHONIOENCODING=utf-8.  The GPU must be free (the coordinator checks).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_PROJECT = os.path.dirname(os.path.dirname(HERE))
GT = os.path.join(ROOT_PROJECT, "probes", "2026-12-09_global_track_rule")
INTERP = os.path.join(GT, "interp")
FIELDS_FILE = os.path.join(GT, "gt_fields.npz")
FIELDS_KEY = "main_n2p0"
STORED = "D:/otus_program_data/probe_cache/global_track_rule_2026-12-09"
LINES = ("psi2S", "Y1S", "Y2S", "Y3S")
DEF_ROOT = "D:/otus_program_data/tmrev_kit"
DEF_REF = "D:/otus_program_data/tmrev_ref"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-chunks", type=int, default=2)
    ap.add_argument("--lines", default=",".join(LINES))
    ap.add_argument("--root", default=DEF_ROOT)
    ap.add_argument("--ref-root", default=DEF_REF)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--piece", type=int, default=0, help="chunk size in pairs (default: the project's 1,000,000); a test option, changes the draws")
    ap.add_argument("--worker", default="", help="internal: one line, in this process")
    return ap.parse_args()


# ------------------------------------------------------------------------------------------------ orchestrator
def orchestrate(a):
    t0 = time.time()
    for line in a.lines.split(","):
        if line not in LINES:
            raise SystemExit("unknown line " + line)
        cmd = [sys.executable, "-B", os.path.abspath(__file__), "--worker", line, "--root", a.root, "--ref-root", a.ref_root,
               "--device", a.device, "--smoke-chunks", str(a.smoke_chunks), "--piece", str(a.piece)] + (["--smoke"] if a.smoke else [])
        print("=== %s: %s" % (line, " ".join(cmd[2:])), flush=True)
        r = subprocess.run(cmd, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if r.returncode != 0:
            raise SystemExit("line %s failed (exit %d)" % (line, r.returncode))
    print("all lines done, %.0f s" % (time.time() - t0))
    for line in a.lines.split(","):
        sub = "smoke/inputs" if a.smoke else "inputs"
        d = os.path.join(a.root, sub, line)
        files = sorted(os.listdir(d))
        nb = sum(os.path.getsize(os.path.join(d, f)) for f in files)
        print("%-6s %3d files %8.1f MB  %s" % (line, len(files), nb / 1e6, d))


# ------------------------------------------------------------------------------------------------ worker
def worker(a):
    line = a.worker
    smoke = a.smoke
    env = os.environ
    env["GI_LINE"], env["GI_MODE"], env["GI_TAG"] = line, "real", "_tmrev"      # real pools; "smoke" only limits the number of chunks here
    env["GI_FIELDS"], env["GI_KEY"] = FIELDS_FILE, FIELDS_KEY
    sys.path.insert(0, INTERP)
    sys.argv = sys.argv[:1]                      # kv5.py (imported far below) reads sys.argv[1] as an integer
    import gi_model as GI  # noqa: E402  (sets the environment of ni_model / ho_model; main() is not run)
    NM, NI = GI.NM, GI.NI
    HM, H, GG, torch = NM.HM, NM.H, NM.GG, NM.torch
    RES, REG = NM.RES, NM.REG
    F64 = torch.float64
    t0 = time.time()
    f = GG.setup(a.device)
    dev = GG.S["dev"]
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=F64, device=dev)
    cells = tuple(int(c) for c in f.RES[RES]["cells"])
    nrow = len(cells)
    ed = H.edges(REG, fine=True)
    nf = ed.size - 1
    edt, pte = torch.as_tensor(ed, device=dev), torch.as_tensor(H.PTE, device=dev)
    kern = GG.S["kernel"]
    saved = kern.cmap.clone()
    maps = NI.load_map(NM.MAP_JSON)
    x_np = np.load(FIELDS_FILE)[FIELDS_KEY]
    x_net = T(x_np)
    if line == "psi2S":
        tab_np = GI.charm_table(cells, dev).cpu().numpy()          # [2, nrow + 1]
    else:
        tab_np = GI.ups_table(cells)                                # [2, nrow + 1]
    tab = T(tab_np)
    out_dir = os.path.join(a.root, "smoke/inputs" if smoke else "inputs", line)
    ref_dir = os.path.join(a.ref_root, "smoke/reference" if smoke else "reference")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)
    mp = json.load(open(NM.MAP_JSON, encoding="utf-8"))
    mpa = lambda k: np.array(mp[k], dtype=np.float64)
    G = GG.S
    np.savez(os.path.join(out_dir, "tables.npz"),
             fields=x_np.astype(np.float64), kb_gev_per_cm=np.float64(mp["KB_GeV_per_cm"]),
             lever_eta_edges=mpa("eta_edges"), lever_mean_pt=mpa("mean_pt"), lever_r_p_cm=mpa("r_p_cm"),
             lever_sigma_rel_pt=mpa("sigma_rel_pt"), lever_sigma_dphi_independent=mpa("sigma_dphi_independent"),
             group_edges=G["edges4"].cpu().numpy(), cell_eta_edges=G["eta_edges"].cpu().numpy(), cell_pt_edges=G["pt_edges"].cpu().numpy(),
             pt_min=np.float64(G["pt_min"]), eta_max=np.float64(G["eta_max"]), n_pt_classes=np.int64(G["n_pt"]),
             cells=np.array(cells, dtype=np.int64), mass_edges=np.asarray(ed, dtype=np.float64), pair_pt_edges=np.asarray(H.PTE, dtype=np.float64),
             steps=np.array(HM.STEPS, dtype=np.float64), m_mu=np.float64(f.M_MU), pass_table=tab_np.astype(np.float64))

    names = ("N", "Nnp", "B")
    hist = {v: torch.zeros(2, nrow, H.NPT, nf, dtype=F64, device=dev) for v in names}
    kept = {v: 0 for v in names}
    is_onia = RES == "J"

    def fill(v, b, mass, p1, p2, cd, w):
        ok = (b >= 0) & (mass >= float(ed[0])) & (mass < float(ed[-1]))
        if is_onia:
            ok = ok & (torch.minimum(p1, p2) >= HM.STEPS[0]) & (torch.maximum(p1, p2) >= HM.STEPS[1])
        ptp = torch.sqrt(torch.clamp(p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cd, min=0.0))
        ipt = torch.clamp(torch.searchsorted(pte, ptp.contiguous(), right=True) - 1, 0, H.NPT - 1)
        im = torch.clamp(torch.searchsorted(edt, mass.contiguous(), right=True) - 1, 0, nf - 1)
        flat = ((b * H.NPT + ipt) * nf + im)[ok]
        ww = w[ok]
        h = hist[v]
        h[0].view(-1).index_add_(0, flat, ww)
        h[1].view(-1).index_add_(0, flat, ww * ww)
        kept[v] += int(ok.sum())

    parts, sums = [], {"pairs": 0, "w": 0.0}
    dt = {}
    piece = a.piece if a.piece > 0 else None
    try:
        for bi, (pool, wv, seedl) in enumerate(HM.blocks()):
            n_pool = int(pool["n"])
            n_use = n_pool if not smoke else min(n_pool, a.smoke_chunks * (piece or GG.PIECE))
            Pd = GG.pool_to_device(pool)
            wall = T(wv)
            idx = np.arange(n_use, dtype=np.int64)
            kern.cmap.zero_()                                   # the network route: the kernel's simulated phi map off
            m = GG.make_model(RES, Pd, idx, [int(s) for s in seedl], n_rep=1, weights=None, piece=piece)
            off = 0
            with torch.no_grad():
                for ci, ch in enumerate(m["chunks"]):
                    n = int(ch["n"])
                    w = wall[off:off + n]
                    pre = NI.prep(ch, GG.group4(ch["eta"]), maps)
                    dpos = torch.as_tensor((pre["d_gen"] >= 0).astype(np.int64), device=dev)      # 1 if D = phi(mu-) - phi(mu+) >= 0
                    for vid, (x, mode) in (("N", (x_net, "all")), ("Nnp", (x_net, "all")), ("B", (None, "off"))):
                        pp, pn, cosd, good = NI.kin(pre, x, mode)
                        mass = NI.mass(pre, pp, pn, cosd, f.M_MU)
                        b = NM.rows_of(pre, pp, pn, good)
                        if vid == "N":
                            ww = w * tab[dpos, b]               # b = -1 selects the last column (weight 1)
                        else:
                            ww = w
                        fill(vid, b, mass, pp, pn, cosd, ww)
                    arrs = {"q": ch["q"], "pt": ch["pt"], "gpt": ch["gpt"], "eta": ch["eta"], "phi": ch["phi"], "r": ch["r"], "center": ch["center"],
                            "eta_r": ch["eta_r"], "cdphi": ch["cdphi"], "pos1": ch["pos1"], "w": w}
                    arrs = {k: v.detach().cpu().numpy() for k, v in arrs.items()}
                    dt = {k: str(v.dtype) for k, v in arrs.items()}
                    fn = "part_%03d_%03d.npz" % (bi, ci)
                    np.savez(os.path.join(out_dir, fn), **arrs)
                    parts.append({"file": fn, "n_pairs": n, "block": bi, "chunk": ci, "sum_w": float(arrs["w"].sum())})
                    sums["pairs"] += n
                    sums["w"] += float(arrs["w"].sum())
                    off += n
            GG.free(m)
            del Pd, wall
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print("[%s] %s block %d: %d of %d pool pairs, %.0f s" % (time.strftime("%H:%M:%S"), line, bi, n_use, n_pool, time.time() - t0), flush=True)
            if smoke:
                break
    finally:
        kern.cmap.copy_(saved)

    hn = {v: hist[v].cpu().numpy() for v in names}
    np.savez(os.path.join(ref_dir, line + ".npz"), cells=np.array(cells), mass_edges=ed, pair_pt_edges=H.PTE, **hn)
    json.dump({"line": line, "smoke": smoke, "pairs": sums["pairs"], "weight_sum": sums["w"], "kept_pairs": kept,
               "totals_sum_w": {v: float(hn[v][0].sum()) for v in names}, "wall_s": time.time() - t0},
              open(os.path.join(ref_dir, line + "_info.json"), "w", encoding="utf-8"), indent=1)
    json.dump({"line": line, "smoke": smoke, "fields_key": FIELDS_KEY, "pairs": sums["pairs"], "parts": parts, "dtypes": dt,
               "n_rows": nrow, "n_pair_pt_bins": int(H.NPT), "n_mass_bins": int(nf), "note": "arrays of a part: see SPEC.md section 2"},
              open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8"), indent=1)
    nbytes = sum(os.path.getsize(os.path.join(out_dir, f_)) for f_ in os.listdir(out_dir))
    print("%s: %d pairs, %d files, %.1f MB written; dtypes %s" % (line, sums["pairs"], len(os.listdir(out_dir)), nbytes / 1e6, dt), flush=True)

    # known answer: the reference histograms against the stored ones of the earlier run (full run only)
    if not smoke and a.piece == 0:
        zf = os.path.join(STORED, "gi_%s_p1.npz" % line)
        if os.path.exists(zf):
            z0 = np.load(zf)
            pairs = (("N", "N"), ("Nnp", "N_nopass" if line == "psi2S" else "Nnp"))
            res = {}
            for mine, theirs in pairs:
                if theirs not in z0.files:
                    print("stored file has no variant", theirs)
                    continue
                d = [float(np.abs(hn[mine][k] - z0[theirs][k]).max() / max(np.abs(z0[theirs][k]).max(), 1e-300)) for k in (0, 1)]
                res[mine] = d
            print("KNOWN ANSWER (reference vs stored %s): largest |difference| / largest bin, [sum w, sum w^2]: %s" % (os.path.basename(zf), json.dumps(res)), flush=True)
            json.dump(res, open(os.path.join(ref_dir, line + "_vs_stored_p1.json"), "w"), indent=1)
        else:
            print("stored file not found:", zf)
    else:
        print("smoke / test run: no comparison with the stored p1 histograms (they cover the whole sample)")


if __name__ == "__main__":
    args = parse()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.worker:
        worker(args)
    else:
        orchestrate(args)
