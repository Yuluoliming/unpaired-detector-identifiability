import os, sys, json, time, math
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import multiprocessing as mp
import horev as H


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(procs, out_json, out_npz):
    t0 = time.time()
    units = [(cid, c) for cid, cfg in H.CONFIGS.items() for c in H.REGIONS[cfg[0]]["cells"]]
    if procs > 1:
        with mp.Pool(procs) as pool:
            outs = pool.map(H.run_unit, units, chunksize=1)
    else:
        outs = [H.run_unit(u) for u in units]
    by = {(o[0], o[1]): o for o in outs}
    curves = {}
    cfgs = {}
    for cid, (region, osk, ssk, ref, variants) in H.CONFIGS.items():
        cells = H.REGIONS[region]["cells"]
        lines = H.REGIONS[region]["lines"]
        excl = set()
        for c in cells:
            for v in variants:
                r = by[(cid, c)][2][v]
                if r["at_bound"] or r["err_delta1e4"] is None or r["err_s"] is None \
                        or not math.isfinite(r["err_delta1e4"]) or not math.isfinite(r["err_s"]):
                    excl.add(c)
        use = [c for c in cells if c not in excl]
        vd = {}
        for v in variants:
            cd = {str(c): by[(cid, c)][2][v] for c in cells}
            vd[v] = dict(
                cells=cd,
                sum_fixed_chi2=sum(cd[str(c)]["fixed_chi2"] for c in cells),
                sum_fixed_ndf=sum(cd[str(c)]["fixed_ndf"] for c in cells),
                sum_fixed_chi2_cells_used=sum(cd[str(c)]["fixed_chi2"] for c in use),
                sum_fixed_ndf_cells_used=sum(cd[str(c)]["fixed_ndf"] for c in use),
                combined_delta1e4=H.combine([cd[str(c)]["delta1e4"] for c in use], [cd[str(c)]["err_delta1e4"] if cd[str(c)]["err_delta1e4"] is not None else np.nan for c in use]),
                combined_s=H.combine([cd[str(c)]["s"] for c in use], [cd[str(c)]["err_s"] if cd[str(c)]["err_s"] is not None else np.nan for c in use]),
            )
        cfgs[cid] = dict(name="%s region %s, OS %s, SS %s" % (cid, region, osk, ssk), region=region, lines=lines,
                         cells=cells, weight_pt=ref is not None, weight_reference=ref, variants_order=variants,
                         excluded_cells=[str(c) for c in sorted(excl)],
                         pt_weights=({str(c): by[(cid, c)][4] for c in cells} if ref else None), variants=vd)
        for c in cells:
            curves.update(by[(cid, c)][3])
    import scipy
    res = dict(task="HOREV1", implementation="Python %s, numpy %s, scipy %s (HOREV2, Sonnet)" % (sys.version.split()[0], np.__version__, scipy.__version__),
               configurations=cfgs, wall_s=time.time() - t0)
    with open(out_json, "w") as f:
        json.dump(clean(res), f, allow_nan=False)
    np.savez_compressed(out_npz, **{k: np.asarray(v, float) for k, v in curves.items()})
    print("done", time.time() - t0)
    for cid in cfgs:
        print(cid, "excluded", cfgs[cid]["excluded_cells"])


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    oj = sys.argv[2] if len(sys.argv) > 2 else "horev1_results.json"
    on = sys.argv[3] if len(sys.argv) > 3 else "horev1_curves.npz"
    main(procs, oj, on)
